"""Fast local validation without CUDA or pretrained weights."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from experiments import checkpoints as run_b200
from experiments import exp2_ssd
from experiments.replay import replay, select, validate
from experiments.trace_hooks import Trace
from ouro import model as om
from storage import direct_io, dram_ssd
from storage.direct_io import Scratch

MIB = 1 << 20


class Fixed:
    """One millisecond per I/O."""

    def start(self):
        pass

    def submit(self, op, slot, request_ms):
        return request_ms, request_ms + 1.0


def synthetic():
    xs = []
    for i in range(96):
        need = 200 + (95 - i) * 5
        xs.append(
            dict(
                logical=i + 1,
                loop=i // 24 + 1,
                layer=i % 24 + 1,
                bytes=64 * MIB,
                fwd_end_ms=i + 1,
                bwd_order=96 - i,
                first_unpack_ms=need,
                reuse_ms=need - i - 1,
                exclusive=True,
                unpacks=1,
            )
        )
    peak = dict(event="backward", lo_ms=140, hi_ms=150, interval_peak_B=40 * 1024 * MIB)
    return dict(
        schema=1,
        tensors=xs,
        env=dict(cfg=dict(num_hidden_layers=24), args=dict(loops=4)),
        link=dict(d2h_ms=0, h2d_ms=0, block_B=64 * MIB),
        peak_interval=peak,
        timeline=[peak, dict(event="end", lo_ms=700, hi_ms=720, interval_peak_B=25 * 1024 * MIB)],
    )


class TestReplay(unittest.TestCase):
    def test_selection(self):
        t = synthetic()
        self.assertEqual(select(t, "longest"), select(t, "first"))
        self.assertEqual([x["logical"] for x in select(t, "uniform")], list(range(1, 97, 4)))
        t["tensors"].pop()
        with self.assertRaises(ValueError):
            validate(t)

    def test_waits_and_peaks(self):
        t = synthetic()
        a, rows = replay(t, "first", 0, 2, 2, Fixed(), "mean")
        self.assertEqual(a["missed"], 24)
        self.assertEqual(a["stall_sum_ms"], 24.0)
        self.assertEqual(a["estimated_reduction_MiB"], 1536)
        self.assertEqual(rows[-1]["shifted_need_ms"], rows[-1]["base_need_ms"] + 23)
        for r in rows:
            self.assertGreaterEqual(r["r_start_ms"], r["w_end_ms"])
        t["tensors"][0]["exclusive"] = False
        b, _ = replay(t, "first", 2, 2, 2, Fixed(), "mean")
        self.assertEqual(b["missed"], 0)
        self.assertEqual(b["released_at_peak_MiB"], 1472)
        t["timeline"][-1]["interval_peak_B"] = 40 * 1024 * MIB
        c, _ = replay(t, "first", 2, 2, 2, Fixed(), "mean")
        self.assertEqual(c["estimated_reduction_MiB"], 0)  # competing optimizer peak

    def test_no_stall_double_counting(self):
        t = synthetic()
        t["link"]["d2h_ms"] = 20
        s, rows = replay(t, "first", 2, 1, 1, Fixed(), "mean")
        self.assertLess(s["on_ssd_at_peak_MiB"], 1536)
        self.assertGreater(s["on_ssd_at_peak_MiB"], 0)
        for x, y in zip(rows, rows[1:]):
            self.assertGreaterEqual(y["r_start_ms"], x["consume_ms"])
        self.assertAlmostEqual(rows[-1]["consume_ms"] - rows[-1]["base_need_ms"], s["stall_sum_ms"])

    def test_reject_input_file(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "existing"
            f.write_text("original")
            with self.assertRaises(ValueError):
                Scratch(f, 4096, 2)
            self.assertEqual(f.read_text(), "original")


class TestSSDConfig(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.env = self.root / ".env"
        self.disk = self.root / "ssd data"
        self.disk.mkdir()
        env_patch = patch.object(direct_io, "ENV_FILE", self.env)
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def test_configure_preserves_model_and_other_settings(self):
        self.env.write_text("OURO_MODEL_DIR=weights\nKEEP=untouched\nSSD_DIR=old\n")
        with (
            patch("sys.argv", ["run_b200.py", "--configure-ssd"]),
            patch("builtins.input", return_value=str(self.disk)),
            patch.object(run_b200, "check_ssd", return_value={"mount_dir": str(self.disk)}),
            patch.object(run_b200, "launch") as launch,
        ):
            run_b200.main()
            launch.assert_not_called()
        self.assertIn("OURO_MODEL_DIR=weights\nKEEP=untouched", self.env.read_text())
        self.assertEqual(self.env.read_text().count("SSD_DIR="), 1)
        self.assertEqual(direct_io.ssd_directory(), str(self.disk))
        with patch.object(om, "ENV_FILE", self.env):
            om.configure_model_dir("other")
            self.assertEqual(direct_io.ssd_directory(), str(self.disk))

    def test_failed_configuration_does_not_replace_previous_path(self):
        self.env.write_text("SSD_DIR=old\n")
        with (
            patch("sys.argv", ["run_b200.py", "--configure-ssd", "--ssd-dir", str(self.disk)]),
            patch.object(run_b200, "check_ssd", side_effect=OSError("no direct I/O")),
            self.assertRaisesRegex(SystemExit, "no direct I/O"),
        ):
            run_b200.main()
        self.assertEqual(self.env.read_text(), "SSD_DIR=old\n")

    def test_missing_blank_and_invalid_ssd_do_not_default_to_cwd(self):
        with self.assertRaisesRegex(ValueError, "SSD_DIR"):
            direct_io.ssd_directory()
        for text in ("SSD_DIR=", "SSD_DIR='  '", "SSD_DIR=missing", "SSD_DIR=.env"):
            self.env.write_text(text)
            with self.assertRaises(ValueError):
                direct_io.ssd_directory()
            self.assertEqual(direct_io.ssd_directory(str(self.disk)), str(self.disk))

    def test_full_profile_and_explicit_overrides(self):
        self.env.write_text("SSD_DIR='ssd data'\n")
        a = run_b200.cli(["--full"])
        self.assertEqual(
            (a.ssd_dir, a.runs, a.steps, a.warmup, a.stress_batch, a.serve),
            (str(self.disk), 3, 20, 3, 64, 8765),
        )
        self.assertFalse(a.toy or a.quick)
        b = run_b200.cli(["--full", "--runs", "2", "--serve", "8910", "--ssd-dir", str(self.root)])
        self.assertEqual((b.runs, b.serve, b.ssd_dir), (2, 8910, str(self.root)))
        self.assertIsNone(run_b200.cli(["--full", "--no-serve"]).serve)
        quick = run_b200.cli(["--quick"])
        self.assertEqual((quick.runs, quick.steps, quick.serve), (1, 5, None))
        fs = {"mount_dir": str(self.disk), "free_B": 6 << 30}
        with (
            patch.object(run_b200, "filesystem", return_value=fs),
            self.assertRaisesRegex(OSError, "6.00"),
        ):
            run_b200.check_ssd(run_b200.cli(["--full", "--backend", "ssd"]))

    def test_standalone_exp2_and_offline_replay(self):
        direct_io.save_ssd_directory(str(self.disk))
        with patch.object(om, "ENV_FILE", self.env):
            self.assertEqual(om.model_dir(), self.root / "Ouro-1.4B")
        cmd = ["exp2_ssd.py", "--out", "results"]
        with patch("sys.argv", cmd + ["--bench-only"]):
            self.assertEqual(exp2_ssd.cli().ssd_dir, str(self.disk))
        self.env.unlink()
        with patch("sys.argv", cmd + ["--trace", "t.json", "--offline", "--reuse-bench", "b.json"]):
            self.assertIsNone(exp2_ssd.cli().ssd_dir)


class TestDram(unittest.TestCase):
    def test_reference_and_sizing(self):
        p = dram_ssd.reference()
        self.assertAlmostEqual(dram_ssd.timing(p, 256 * MIB)["read"], 1000 * 0.25 / 6.8)
        self.assertAlmostEqual(dram_ssd.timing(p, 64 * MIB)["write"], 1000 * 0.0625 / 4.1)
        self.assertEqual(dram_ssd.timing(p, 256 * MIB, True), {"read": 39.0, "write": 62.0})
        p["summary"][0]["GiB_s"] = 0
        with self.assertRaises(ValueError):
            dram_ssd.timing(p, MIB)

    def test_in_memory_payload_and_time_budget(self):
        length = 8192
        with dram_ssd.host_memory(length) as mem:
            disk = dram_ssd.DramStore(mem, 4096, 2, dict(write=5.0, read=3.0))
            buf = bytearray(b"b" * 4096)
            with (
                patch("storage.dram_ssd.time.perf_counter", side_effect=[10.0, 10.003, 10.01]),
                patch("storage.dram_ssd.time.sleep") as sleep,
            ):
                disk.op("write", 1, buf)
                self.assertAlmostEqual(sleep.call_args.args[0], 0.0019)
            buf[:] = b"a" * 4096
            disk.op("write", 0, buf)
            disk.op("read", 1, buf)
            self.assertEqual(buf, b"b" * 4096)
            disk.op("read", 0, buf)
            self.assertEqual(buf, b"a" * 4096)
            with self.assertRaises(ValueError):
                disk.op("write", 2, buf)

    def test_profile_bypasses_disk_and_preserves_budget(self):
        with tempfile.TemporaryDirectory() as tmp, patch("storage.dram_ssd.probe") as probe:
            a = run_b200.cli(["--full", "--no-probe"])
            self.assertEqual(a.backend, "dram")
            self.assertEqual(run_b200.check_ssd(a), {})
            path = Path(tmp)
            profile = dram_ssd.prepare_profile(a, path)
            b = run_b200.cli(["--full", "--ssd-profile", str(path / "ssd_profile.json")])
            self.assertEqual(dram_ssd.prepare_profile(b, path), profile)
            probe.assert_not_called()
        self.assertEqual(dram_ssd.PROBE_WRITE, 224 * MIB)
        self.assertEqual(dram_ssd.PROBE_READ, 208 * MIB)

    def test_no_fallback_when_memory_is_exhausted(self):
        with (
            patch("storage.dram_ssd.check_ram", side_effect=MemoryError),
            patch("storage.dram_ssd.Scratch") as scratch,
            self.assertRaises(MemoryError),
            dram_ssd.host_memory(8192),
        ):
            self.fail("allocation should fail")
        scratch.assert_not_called()

    def test_actual_checkpoint_restore_all_grads(self):
        from concurrent.futures import ThreadPoolExecutor

        from experiments.train_dram import Transfers

        torch.manual_seed(100)
        torch.set_num_threads(1)
        cfg = dict(zip(om.KEYS, (32, 3, 64, 128, 2, 16)))
        cfg.update(rms_norm_eps=1e-5, rope_theta=10000.0)
        net = om.Ouro(cfg)
        ids = torch.randint(1, 128, (2, 16))
        size = 2 * 16 * 32 * 4
        base = net(ids, 4)
        base.backward()
        expected = [p.grad.clone() for p in net.parameters()]
        net.zero_grad(set_to_none=True)
        with dram_ssd.host_memory(3 * size) as mem, ThreadPoolExecutor(max_workers=1) as pool:
            store = dram_ssd.DramStore(mem, size, 3, dict(read=0.1, write=0.1))
            pipe = Transfers(store, pool, (2, 16, 32), torch.float32, ids.device)
            with torch.autograd.graph.saved_tensors_hooks(pipe.pack, pipe.unpack):
                measured = net(ids, 4, pipe)
            measured.backward()
            self.assertEqual(pipe.copied, 3)
            torch.testing.assert_close(measured, base)
            for weight, grad in zip(net.parameters(), expected):
                torch.testing.assert_close(weight.grad, grad)


class TestModel(unittest.TestCase):
    def test_download_in_working_directory_and_reuse(self):
        def download(repo, name, *, revision, local_dir, token):
            self.assertEqual((repo, revision, token), (om.MODEL, om.REV, False))
            (Path(local_dir) / name).write_bytes(b"fixture")

        hub = Mock()
        hub.hf_hub_download.side_effect = download
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            root = cwd / "Ouro-1.4B"
            expected = root / "config.json", root / "model.safetensors"
            with (
                patch.object(om, "ENV_FILE", cwd / ".env"),
                patch.object(Path, "cwd", return_value=cwd),
                patch.dict("sys.modules", {"huggingface_hub": hub}),
            ):
                self.assertEqual(om.files(None), expected)
                self.assertTrue(all(path.is_file() for path in expected))
                hub.hf_hub_download.reset_mock()
                self.assertEqual(om.files(None), expected)
                hub.hf_hub_download.assert_not_called()
                expected[0].unlink()
                om.files(None)
                self.assertEqual(hub.hf_hub_download.call_count, 1)
                self.assertEqual(hub.hf_hub_download.call_args.args[1], "config.json")

    def test_configure_local_folder_and_download_only_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "model storage" / "Ouro"
            env = Path(folder) / "repo" / ".env"
            env.parent.mkdir()
            with patch.object(om, "ENV_FILE", env):
                om.configure_model_dir(str(root))
                self.assertEqual(om.model_dir(), root)
                config, weights = root / "config.json", root / "model.safetensors"
                root.mkdir(parents=True)
                weights.write_bytes(b"local")
                hub = Mock()
                hub.hf_hub_download.side_effect = lambda *a, **kw: config.write_text("{}")
                with patch.dict("sys.modules", {"huggingface_hub": hub}):
                    self.assertEqual(om.files(None), (config, weights))
                    self.assertEqual(om.files(), (config, weights))
                hub.hf_hub_download.assert_called_once_with(
                    om.MODEL, "config.json", revision=om.REV, local_dir=str(root), token=False
                )
                self.assertEqual(weights.read_bytes(), b"local")

    def test_relative_dotenv_is_anchored_to_repo_and_preserves_other_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            env = Path(folder) / ".env"
            env.write_text("KEEP=original\nOURO_MODEL_DIR=old\n")
            with patch.object(om, "ENV_FILE", env):
                om.configure_model_dir("dir with spaces/Ouro")
                self.assertIn("KEEP=original", env.read_text())
                self.assertEqual(env.read_text().count("OURO_MODEL_DIR="), 1)
                self.assertEqual(om.model_dir(), env.parent / "dir with spaces/Ouro")
                env.write_text("OURO_MODEL_DIR=~/models/other\n")
                self.assertEqual(om.model_dir(), Path.home() / "models/other")

    def test_invalid_model_setting_fails_before_download(self):
        with tempfile.TemporaryDirectory() as folder:
            env = Path(folder) / ".env"
            with patch.object(om, "ENV_FILE", env):
                for data in ("OTHER=1", "OURO_MODEL_DIR=", "OURO_MODEL_DIR='  '"):
                    env.write_text(data)
                    with self.assertRaisesRegex(ValueError, "OURO_MODEL_DIR"):
                        om.files()
                with self.assertRaises(NotADirectoryError):
                    om.configure_model_dir(str(env))
                self.assertEqual(env.read_text(), data)

    def test_explicit_model_directory_is_offline(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("sys.modules", {"huggingface_hub": None}),
        ):
            root = Path(folder)
            env = root / ".env"
            env.write_text("OURO_MODEL_DIR=elsewhere\n")
            with patch.object(om, "ENV_FILE", env):
                with self.assertRaisesRegex(FileNotFoundError, "model.safetensors"):
                    om.files(root)
                files = root / "config.json", root / "model.safetensors"
                for path in files:
                    path.touch()
                self.assertEqual(om.files(root), files)

    def test_full_shape(self):
        cfg = dict(zip(om.KEYS, om.DIMS))
        cfg.update(rms_norm_eps=1e-5, rope_theta=10000.0)
        with torch.device("meta"):
            m = om.Ouro(cfg)
        self.assertEqual(len(m.state_dict()), 269)
        self.assertEqual(sum(p.numel() for p in m.parameters()), 1434652673)

    def test_all_96_checkpoints(self):
        torch.manual_seed(123)
        torch.set_num_threads(1)
        c = dict(zip(om.KEYS, (32, 24, 64, 128, 2, 16)))
        c.update(rms_norm_eps=1e-5, rope_theta=10000.0)
        model = om.Ouro(c)
        ids = torch.randint(1, 128, (2, 16))
        baseline = model(ids, 4)
        baseline.backward()
        ref = [p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        tr = Trace(False, 96)
        tr.mark("forward")
        with torch.autograd.graph.saved_tensors_hooks(tr.pack, tr.unpack):
            loss = model(ids, 4, tr)
        tr.mark("backward")
        loss.backward()
        tr.mark("end")
        xs, evs = tr.finish()
        self.assertEqual(len(xs), 96)
        self.assertEqual([x["bwd_order"] for x in xs], list(range(96, 0, -1)))
        self.assertEqual([x["logical"] for x in xs if not x["exclusive"]], [25, 49, 73])
        self.assertTrue(all(x["storage_free_hi_ms"] >= x["first_unpack_ms"] for x in xs))
        torch.testing.assert_close(loss, baseline)
        for p, g in zip(model.parameters(), ref):
            torch.testing.assert_close(p.grad, g)
        json.dumps([xs, evs], allow_nan=False)


if __name__ == "__main__":
    unittest.main()
