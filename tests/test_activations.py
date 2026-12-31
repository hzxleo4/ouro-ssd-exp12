"""Small real backward passes. No SSD access, network, or checkpoint download."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments import study
from experiments.measure import Runner, compare
from ouro import model as om
from ouro.activations import Inventory, discover
from ouro.runtime import flash
from storage import dram_ssd as dram
from storage.activations import Pool, Session
from visualize import generate


class ActivationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(47)
        self.device = torch.device("cpu")
        self.net = om.build(None, True, self.device)
        self.ids = torch.randint(1, 256, (2, 16))
        self.a = SimpleNamespace(
            toy=True, head="original", loops=2, attention="flash", warmup=0, steps=1
        )

    def resident(self, policy):
        self.net.zero_grad(set_to_none=True)
        with flash(self.a):
            loss = self.net(self.ids, self.a.loops, head=self.a.head, policy=policy)
            loss.backward()
        return loss.detach(), [
            p.grad.clone() if p.grad is not None else None for p in self.net.parameters()
        ]

    def check_grad(self, ref, loss):
        y, grads = ref
        torch.testing.assert_close(y, loss.detach())
        for g, p in zip(grads, self.net.parameters()):
            torch.testing.assert_close(g, p.grad)

    def test_recompute_is_exact(self):
        ref = self.resident("none")
        for p in om.POLICIES[1:]:
            with self.subTest(policy=p):
                self.check_grad(ref, self.resident(p)[0])

    def test_unique_allocations_and_shapes(self):
        d = discover(self.net, self.ids, self.a, "none")
        s = d.summary()
        self.assertEqual(d.payload, sum(s["by_tag"].values()))
        self.assertEqual(d.payload, sum(s["by_loop"].values()))
        self.assertEqual(
            d.payload, sum(x["bytes"] for tag in s["shapes"].values() for x in tag.values())
        )
        self.assertGreater(s["save_calls"], len(d.items))
        self.assertIn("parameters", s["excluded_saves"])
        self.assertIn("rope", s["excluded_saves"])
        self.assertIn("loss", s["by_tag"])
        self.assertGreater(d.payload, discover(self.net, self.ids, self.a, "layer").payload)
        self.assertEqual(set(d.sizes), set(range(1, 14)))

    def test_sliced_transposed_shared_storage(self):
        book = Inventory(self.net, 2)
        book.enter(1)
        x = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        a, b = x[:, 1:5].T, x[2:, 2:]
        book.pack(a)
        book.pack(b)
        self.assertEqual(len(book.items), 1)
        self.assertEqual(book.payload, 96)
        book.enter(2)
        book.pack(x + 1)
        self.assertEqual(set(book.uses.values()), {1, 2})
        book.items[0].start = 256
        data = torch.cat((torch.zeros(256, dtype=torch.uint8), x.flatten().view(torch.uint8)))
        for view, meta in zip((a, b), book.plan):
            restored = meta.restore(data, book.items[0])
            self.assertEqual(restored.stride(), view.stride())
            torch.testing.assert_close(view, restored)

    def full(self, leads):
        ref = self.resident("none")
        plan = discover(self.net, self.ids, self.a, "none")
        with Pool(plan, dram.reference(), self.device).open() as pool:
            for lead in leads:
                self.net.zero_grad(set_to_none=True)
                tr = Session(pool, lead)
                with flash(self.a):
                    with torch.autograd.graph.saved_tensors_hooks(tr.pack, tr.unpack):
                        loss = self.net(
                            self.ids, self.a.loops, head=self.a.head, policy="none", watch=tr
                        )
                    tr.backward()
                    loss.backward()
                    stats = tr.finish()
                self.check_grad(ref, loss)
                self.assertEqual(stats["read_B"], pool.arena)
                self.assertEqual(stats["write_B"], pool.arena)
                self.assertEqual(stats["payload_ssd_write_B"], 0)
                self.assertEqual(len(tr.events), 2 * len(plan.sizes))
                self.assertEqual(stats["read_groups"], len(plan.sizes))
                self.assertEqual(len(tr.seen), len(plan.items))
                reads = [x for x in tr.events if x["op"] == "read"]
                self.assertTrue(all(x["slack_ms"] is not None for x in reads))
                if lead == 0:
                    self.assertEqual(stats["demand_groups"], len(plan.sizes))
                if lead > 0:
                    self.assertLess(stats["demand_groups"], len(plan.sizes))

    def test_offload_preserves_all_gradients(self):
        with patch("storage.dram_ssd.Scratch", side_effect=AssertionError):
            self.full([-1, 0, 1, 2, 4, 12])

    def test_merged_head_one_loop(self):
        self.a.head = "merged"
        self.a.loops = 1
        self.full([0, 2])

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 only")
    def test_cuda_bf16_flash(self):
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.ids = self.ids.to(self.device)
        self.net = self.net.to(self.device, dtype=torch.bfloat16)
        self.a.toy = False
        self.full([-1, 0, 2])

    def test_prime_keeps_weights(self):
        before = [t.detach().clone() for t in self.net.parameters()]
        bench = Runner(om.Trainer(self.net, False), self.ids, self.a)
        bench.prime()
        self.assertTrue(bench.trainer.opt.state)
        for t, x in zip(self.net.parameters(), before):
            torch.testing.assert_close(t, x, rtol=0, atol=0)
        self.assertEqual(bench.measure("none")[0]["grad_rel"], 0)

    def test_select_min_and_best_independently(self):
        def timing(t):
            return dict(status="ok", wall_ms=t, peak_B=1000)

        data = dict(
            policies={"none": timing(100), "layer": timing(130)},
            sweep=[dict(lead=k, **timing(t)) for k, t in [(-1, 180), (0, 140), (1, 104), (2, 101)]],
        )
        compare(data, 5)
        self.assertEqual(data["decision"]["minimum"], 1)
        self.assertEqual(data["decision"]["best"], 2)
        self.assertEqual(data["sweep"][1]["hidden_pct"], 50)
        compare(data, 0)
        self.assertIsNone(data["decision"]["minimum"])
        data["policies"]["none"] = {"status": "oom"}
        compare(data, 5)
        self.assertIsNone(data["sweep"][2]["hidden_pct"])
        self.assertIsNone(data["decision"]["minimum"])

    def test_no_physical_backend(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in (["--backend", "ssd"], ["--leads", "-1"], ["--leads", "25"], ["--full"]):
                with self.assertRaises(SystemExit):
                    study.cli(["--exp3", "--toy", *flags])

    def test_breakdown_has_no_offload_dependency(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            target = Path(temp) / "breakdown"
            with (
                patch("experiments.study.calibration", side_effect=AssertionError),
                patch("experiments.study.Pool", side_effect=AssertionError),
                patch("experiments.study.run_exp3", side_effect=AssertionError),
            ):
                study.main(
                    [
                        "--breakdown",
                        "--toy",
                        "--out",
                        str(target),
                        "--steps",
                        "1",
                        "--warmup",
                        "0",
                        "--no-serve",
                    ]
                )
            result = json.loads((target / "study.json").read_text())
            self.assertEqual(result["experiment"], "breakdown")
            self.assertEqual(tuple(result["policies"]), om.POLICIES)
            self.assertEqual(result["sweep"], [])
            self.assertNotIn("decision", result)
            self.assertTrue((target / "recompute.csv").is_file())
            self.assertTrue((target / "activations.csv").is_file())
            for name in ("baseline.csv", "prefetch.csv", "transfers.csv", "ssd_profile.json"):
                self.assertFalse((target / name).exists())

    def test_default_outputs_are_separate(self):
        a = study.cli(["--breakdown", "--toy"])
        b = study.cli(["--exp3", "--toy"])
        self.assertTrue(a.out.startswith("ouro_results_breakdown_"))
        self.assertTrue(b.out.startswith("ouro_results_exp3_"))
        self.assertFalse(a.leads)
        self.assertIn(0, b.leads)

    def test_once_per_suite_and_report(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            target = Path(temp) / "exp"
            with (
                patch("storage.dram_ssd.probe", return_value=dram.reference()) as probe,
                patch("experiments.study.run_breakdown", side_effect=AssertionError),
                patch("ouro.activations.Inventory.summary", side_effect=AssertionError),
                patch("experiments.study.discover", wraps=discover) as catalog,
            ):
                study.main(
                    [
                        "--exp3",
                        "--toy",
                        "--ssd-dir",
                        temp,
                        "--out",
                        str(target),
                        "--steps",
                        "1",
                        "--warmup",
                        "0",
                        "--leads",
                        "1,2,2",
                        "--no-serve",
                    ]
                )
            probe.assert_called_once()
            result = json.loads((target / "study.json").read_text())
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["budget"]["probe_count"], 1)
            self.assertEqual(result["experiment"], "exp3")
            self.assertEqual(list(result["policies"]), ["none"])
            self.assertEqual(result["reference_policy"], "none")
            self.assertEqual(catalog.call_count, 1)
            self.assertEqual(catalog.call_args.args[-1], "none")
            self.assertTrue((target / "baseline.csv").is_file())
            self.assertTrue((target / "prefetch.csv").is_file())
            self.assertFalse((target / "recompute.csv").exists())
            self.assertFalse((target / "activations.csv").exists())
            self.assertEqual([x["lead"] for x in result["sweep"]], [-1, 0, 1, 2])
            self.assertEqual(
                generate(target.with_suffix(".zip")).read_bytes(), (target / "report.html").read_bytes()
            )
            self.assertTrue((target / "transfers.csv").is_file())


if __name__ == "__main__":
    unittest.main()
