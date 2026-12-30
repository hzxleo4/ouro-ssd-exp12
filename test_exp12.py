"""Fast local validation without CUDA or pretrained weights."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

import ouro_model as om
from direct_io import Scratch
from replay import replay, select, validate
from trace_hooks import Trace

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
