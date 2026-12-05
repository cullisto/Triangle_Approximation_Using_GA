import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import lpips_sweep


class SweepPlanTests(unittest.TestCase):
    def test_default_cartesian_product_and_measured_estimate(self):
        args = lpips_sweep.parse_args(["--plan-only", "--population-ms", "17.428717"])
        rows = lpips_sweep.plan(args)
        self.assertEqual({(r["generations"], r["shapes"]) for r in rows},
                         {(100, 50), (100, 100), (200, 50), (200, 100)})
        self.assertEqual(sum(r["runs"] for r in rows), 24)
        self.assertAlmostEqual(sum(r["estimated_total_minutes"] for r in rows), 78.4292265)
        self.assertEqual(rows[0]["candidate_evaluations_per_run"], 250000)

    def test_rejects_invalid_or_ambiguous_conditions(self):
        for args in (["--generations", "100", "100"], ["--shapes", "0"], ["--seeds", "0", "0"],
                     ["--generations", "10"], ["--width", "32"], ["--population-ms", "nan"], ["--resume"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    lpips_sweep.parse_args(args)


HAS_WEIGHTS = (importlib.util.find_spec("torch") is not None and
               importlib.util.find_spec("lpips") is not None and
               (ROOT / "Out/model-cache/hub/checkpoints/alexnet-owt-7be5be79.pth").is_file())


@unittest.skipUnless(HAS_WEIGHTS, "Optional LPIPS dependencies and cached AlexNet weights required")
class SweepIntegrationTests(unittest.TestCase):
    def test_budgets_are_separate_and_resume_preserves_completed_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sweep"
            args = ["--output", str(out), "--images", "img/pearl_earring.jpg", "--generations", "2", "3",
                    "--shapes", "2", "3", "--seeds", "0", "--population", "4", "--elite-count", "1",
                    "--width", "64", "--height", "64", "--device", "cpu"]
            with contextlib.redirect_stdout(io.StringIO()):
                lpips_sweep.main(args)
            rows = json.loads((out / "progress.json").read_text())["completed"]
            self.assertEqual(len(rows), 4)
            self.assertEqual({(r["max_generations"], r["shapes"]) for r in rows}, {(2, 2), (2, 3), (3, 2), (3, 3)})
            with (out / "aggregate.csv").open(encoding="utf-8-sig", newline="") as stream:
                aggregate = list(csv.DictReader(stream))
            self.assertEqual(len(aggregate), 4)
            self.assertTrue(all(r["n"] == "1" for r in aggregate))
            self.assertTrue((out / "lpips_grid_pearl_earring.png").is_file())
            self.assertEqual(len(list((out / "figures").glob("*/comparison_pearl_earring_best.png"))), 4)
            original = rows[0]
            untouched = out / "runs" / rows[-1]["run"] / "result.json"
            unchanged_bytes = untouched.read_bytes()
            interrupted = out / "runs" / original["run"] / "result.json"
            raw = out / "raw" / original["run"] / "1/2.json"
            raw_before = raw.read_bytes()
            interrupted.unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                lpips_sweep.main([*args, "--resume"])
            resumed = json.loads((out / "progress.json").read_text())["completed"]
            self.assertEqual(len(resumed), 4)
            retried = next(r for r in resumed if r["max_generations"] == 2 and r["shapes"] == 2)
            self.assertTrue(retried["run"].endswith("attempt_2"))
            self.assertEqual(retried["best_gene_sha256"], original["best_gene_sha256"])
            self.assertEqual(raw.read_bytes(), raw_before)
            self.assertEqual(untouched.read_bytes(), unchanged_bytes)
            with contextlib.redirect_stdout(io.StringIO()):
                lpips_sweep.main([*args, "--resume"])
            self.assertFalse(list(out.rglob("attempt_3")))
            manifest_before = (out / "manifest.json").read_bytes()
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                lpips_sweep.main([*args, "--resume", "--generations", "2", "4"])
            self.assertEqual((out / "manifest.json").read_bytes(), manifest_before)


if __name__ == "__main__":
    unittest.main()
