"""Fixed-work pipeline: actual autograd, one service lane and reproducible reports."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiments import pipeline as pipe
from experiments import study
from ouro import model as om
from ouro.activations import discover
from storage import dram_ssd as dram
from visualize import generate


def config(*extra):
    return study.cli(["--exp3", "--pipeline", "--toy", "--no-serve", *extra])


class PipelineTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(37)

    def test_cli(self):
        a = config()
        self.assertEqual((a.batches, a.windows, a.global_batch, a.lead), ([1, 2, 4], [1, 2], 8, 2))
        self.assertEqual(config("--batch", "2", "--windows", "4,4").windows, [1, 4])
        self.assertEqual(config("--global-batch", "6").batches, [1, 2])
        self.assertEqual(study.cli(["--exp3", "--toy"]).steps, 3)
        invalid = [
            ["--batch", "0"],
            ["--batches", "1,3"],
            ["--global-batch", "0"],
            ["--windows", "0"],
            ["--leads", "2"],
            ["--lead", "25"],
            ["--batch", "2", "--batches", "2"],
            ["--max-host-gib", "nan"],
            ["--backend", "ssd"],
        ]
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in invalid:
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    config(*flags)
            for flags in (["--breakdown", "--pipeline"], ["--exp3", "--windows", "2"]):
                with self.assertRaises(SystemExit):
                    study.cli(["--toy", *flags])

    def test_fifo(self):
        self.assertEqual(
            list(pipe.schedule(3, 2)), [("F", 0), ("F", 1), ("B", 0), ("F", 2), ("B", 1), ("B", 2)]
        )
        for w in (1, 2, 4):
            live = set()
            for phase, i in pipe.schedule(8, w):
                slot = i % w
                if phase == "F":
                    self.assertNotIn(slot, live)
                    live.add(slot)
                else:
                    live.remove(slot)
            self.assertFalse(live)

    def check_all_gradients(self, device):
        gpu = device.type == "cuda"
        a = config("--loops", "2", "--seq", "16", "--global-batch", "4")
        a.toy = not gpu
        model = om.build(None, True, device)
        if gpu:
            model = model.bfloat16()
        ids = torch.randint(1, 256, (4, a.seq), device=device)
        tr = om.Trainer(model, gpu)
        tr.sample = lambda: torch.cat(
            [p.grad.detach().flatten().float() for p in tr.params if p.grad is not None]
        ).cpu()
        full = pipe.group(tr, (ids,), a)[-1]
        chunks = ids.split(1)
        ref = pipe.group(tr, chunks, a)[-1]
        if not gpu:
            torch.testing.assert_close(full, ref, rtol=1e-4, atol=2e-6)
        book = discover(model, chunks[0], a, "none")
        with patch("storage.dram_ssd.Scratch", side_effect=AssertionError):
            for w, lead in [(1, -1), (1, 2), (2, 2), (4, 0)]:
                with (
                    self.subTest(w=w, lead=lead),
                    pipe.slots(book, dram.reference(), device, w) as slots,
                ):
                    self.assertEqual(len(set(id(p.worker) for p in slots)), 1)
                    self.assertEqual(len(set(p.address for p in slots)), w)
                    r, spans, ops, sample = pipe.group(tr, chunks, a, slots, lead)
                    torch.testing.assert_close(ref, sample)
                    self.assertEqual(r["write_B"], r["read_B"])
                    self.assertEqual(r["write_B"], 4 * slots[0].arena)
                    self.assertEqual(r["payload_ssd_write_B"], 0)
                    self.assertEqual(len(ops), 8 * len(book.sizes))
                    self.assertEqual(
                        [(x["phase"], x["micro"]) for x in spans], list(pipe.schedule(4, w))
                    )
                    self.assertLessEqual(r["service_ms"], r["wall_ms"])
                    self.assertTrue(all(x["ready_ms"] <= y["start_ms"] for x, y in zip(ops, ops[1:])))
                    self.assertTrue(all(p.address is not None for p in slots))
                self.assertTrue(all(p.address is None for p in slots))

    def test_gradients_and_single_lane(self):
        self.check_all_gradients(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 only")
    def test_cuda_pipeline(self):
        self.check_all_gradients(torch.device("cuda", torch.cuda.current_device()))

    def test_matched_ratios(self):
        rows = [
            dict(batch=b, mode=m, window=w, status="ok", wall_ms=t, target_ms=500)
            for b, m, w, t in [
                (1, "resident", 1, 100),
                (1, "sync", 1, 1100),
                (1, "async", 1, 800),
                (1, "pipeline", 2, 640),
                (2, "async", 1, 640),
                (2, "pipeline", 2, 800),
            ]
        ]
        pipe.compare(rows)
        self.assertAlmostEqual(rows[3]["pipeline_gain_pct"], 25)
        self.assertAlmostEqual(rows[3]["hidden_pct"], 46)
        self.assertAlmostEqual(rows[3]["io_floor_x"], 5)
        self.assertAlmostEqual(rows[4]["batch_gain_pct"], 25)
        self.assertAlmostEqual(rows[5]["pipeline_gain_pct"], -20)
        self.assertIsNone(rows[5]["overhead_pct"])

    def test_one_probe_and_offline_zip(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(temp) / "result"
            with patch("storage.dram_ssd.probe", return_value=dram.reference()) as probe:
                study.main(
                    [
                        "--exp3",
                        "--pipeline",
                        "--toy",
                        "--no-serve",
                        "--ssd-dir",
                        temp,
                        "--out",
                        str(out),
                        "--loops",
                        "1",
                        "--global-batch",
                        "2",
                        "--batches",
                        "1,2",
                        "--steps",
                        "2",
                        "--warmup",
                        "1",
                    ]
                )
            probe.assert_called_once()
            s = json.loads((out / "study.json").read_text())
            self.assertEqual(s["status"], "ok")
            self.assertEqual(s["budget"]["payload_ssd_write_B"], 0)
            self.assertEqual(len(s["rows"]), 7)
            for r in s["rows"]:
                self.assertAlmostEqual(r["tokens_s"] * r["wall_ms"], 32000)
                self.assertEqual(len(r["timeline"]["spans"]), 2 * r["micros"])
            for name in ("steps", "schedule", "transfers", "batch_summary"):
                self.assertTrue((out / (name + ".csv")).is_file())
            self.assertEqual(len((out / "steps.csv").read_text().splitlines()), 15)
            report = (out / "report.html").read_bytes()
            self.assertIn(b"exp3_pipeline", report)
            self.assertEqual(generate(out.with_suffix(".zip")).read_bytes(), report)

    def test_partial_without_disk_fallback(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(temp) / "partial"
            with patch("storage.dram_ssd.Scratch", side_effect=AssertionError):
                study.main(
                    [
                        "--exp3",
                        "--pipeline",
                        "--toy",
                        "--no-serve",
                        "--out",
                        str(out),
                        "--batch",
                        "1",
                        "--global-batch",
                        "2",
                        "--max-host-gib",
                        "0.000001",
                        "--loops",
                        "1",
                    ]
                )
            s = json.loads((out / "study.json").read_text())
            self.assertEqual(s["status"], "partial")
            self.assertEqual([r["status"] for r in s["rows"]], ["ok"] + ["host_limit"] * 3)
            self.assertEqual(s["budget"]["probe_count"], 0)
            self.assertNotIn("wall_ms", s["rows"][-1])

    def test_resident_oom_has_no_fictitious_baseline(self):
        real = pipe.measure

        def measure(tr, chunks, a, pools, lead, ref):
            if not pools:
                raise torch.cuda.OutOfMemoryError()
            return real(tr, chunks, a, pools, lead, ref)

        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(temp) / "oom"
            with patch("experiments.pipeline.measure", side_effect=measure):
                study.main(
                    [
                        "--exp3",
                        "--pipeline",
                        "--toy",
                        "--no-serve",
                        "--out",
                        str(out),
                        "--batch",
                        "1",
                        "--global-batch",
                        "2",
                        "--loops",
                        "1",
                    ]
                )
            s = json.loads((out / "study.json").read_text())
            self.assertEqual(s["rows"][0]["status"], "oom")
            self.assertNotIn("wall_ms", s["rows"][0])
            self.assertEqual(s["rows"][-1]["reference"], "layer")
            self.assertIsNone(s["rows"][-1]["overhead_pct"])
            self.assertIsNotNone(s["rows"][-1]["pipeline_gain_pct"])


if __name__ == "__main__":
    unittest.main()
