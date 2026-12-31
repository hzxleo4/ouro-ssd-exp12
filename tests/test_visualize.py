"""Run with python -m unittest -v test_visualize, no GPU or third-party library."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from ouro.common import package
from visualize import collect, generate


class ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "ouro_results_001"
        self.root.mkdir()

    def test_partial_run_and_archive(self):
        one = self.root / "r01_main_s1024_b16_exp1"
        two = self.root / "r01_main_s1024_b16_exp2"
        one.mkdir()
        two.mkdir()
        (self.root / "suite.json").write_text("{}")
        (one / "status.json").write_text('{"status":"ok","baseline_median_ms":31}')
        (self.root / "baseline.csv").write_text(
            "case,status,phase,median_ms,tokens_s,peak_B\n"
            "r01_main_s1024_b16,ok,end,31,528516,30000000000\n"
            "r01_stress_s1024_b64,oom,forward,,,\n"
        )
        (two / "environment.json").write_text(
            '{"args":{"reuse_bench":"private-path"},"host":"private-host"}'
        )
        (two / "calibration.json").write_text(
            '{"summary":[{"profile":"read","op":"read","qd":1,"GiB_s":6.8}]}'
        )
        (two / "replay_summary.csv").write_text(
            "mode,policy,lead,run,stall_sum_ms\nlive,first,2,1,0.0\nmean,first,2,1,1.0\n"
        )
        (two / "replay_layers.csv").write_text(
            "mode,policy,lead,run,logical,layer\nmean,first,2,1,9,9\nlive,first,2,1,6,6\n"
        )
        data = collect(self.root)
        a, b = data["cases"]
        self.assertEqual(a["layers"][0][0][0], 6)
        self.assertEqual(a["layers"][1][0][0], 9)
        self.assertTrue(a["reused"])
        self.assertEqual(a["bandwidth"][0]["GiB_s"], 6.8)
        self.assertIsNone(b["peak"])
        self.assertEqual(b["status"], "oom")
        page = generate(self.root)
        payload = page.read_bytes()
        self.assertNotIn(b"private-host", payload)
        self.assertNotIn(b"private-path", payload)
        self.assertNotIn(b"<!--OURO_DATA-->", payload)
        bundle = self.root.with_suffix(".zip")
        package(self.root, bundle)
        with zipfile.ZipFile(bundle) as z:
            self.assertEqual(z.read(self.root.name + "/report.html"), payload)
        self.assertEqual(generate(bundle).read_bytes(), payload)

    def test_old_zip_and_embedded_text(self):
        bundle = self.base / "old.zip"
        trace = {
            "env": {"args": {"toy": True}, "device": "</script><b>unsafe"},
            "baseline_median_ms": 3.1,
            "timeline": [],
            "tensors": [],
        }
        with zipfile.ZipFile(bundle, "w") as z:
            z.writestr("past/trace_00/trace.json", json.dumps(trace))
            z.writestr("../bad.json", "ignore")
        self.assertEqual(collect(bundle)["cases"][0]["ms"], 3.1)
        self.assertNotIn("</script><b>unsafe", generate(bundle).read_text(encoding="utf-8"))
        self.assertFalse((self.base / "bad.json").exists())

    def test_empty(self):
        with self.assertRaises(ValueError):
            generate(self.root)


if __name__ == "__main__":
    unittest.main()
