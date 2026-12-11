import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hybrid_loss import HybridLoss
import experiment
import lpips_sweep
import sample


class HybridLossTests(unittest.TestCase):
    def test_formula_and_zero_endpoint_without_lpips(self):
        target = np.zeros((2, 2, 3), dtype=np.uint8)
        images = np.stack([target, np.full_like(target, 255)])

        class FixedLPIPS:
            metadata = {"name": "test"}
            def batch(self, target, images):
                return np.array([0.2, 0.4])[:len(images)]

        zero = HybridLoss(mix_lambda=0)
        np.testing.assert_array_equal(zero.batch(target, images), [0, 1])
        self.assertIsNone(zero.perceptual)
        mixed = HybridLoss(mix_lambda=0.25, perceptual=FixedLPIPS())
        np.testing.assert_allclose(mixed.batch(target, images), [0.05, 0.85])
        np.testing.assert_allclose(HybridLoss(1, perceptual=FixedLPIPS()).batch(target, images), [0.2, 0.4])
        self.assertEqual(mixed.metadata["lambda"], 0.25)

    def test_invalid_lambdas_shapes_and_unique_paths(self):
        for value in (-0.01, 1.01, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                HybridLoss(value)
        with self.assertRaises(ValueError):
            HybridLoss(0).batch(np.zeros((2, 2, 3)), np.zeros((0, 2, 2, 3)))
        for args in (["--lambdas", "0", "0"], ["--lambdas", "nan"], ["--lambdas", "1.1"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                lpips_sweep.parse_args(args)
        self.assertNotEqual(lpips_sweep.lambda_id(0.25), lpips_sweep.lambda_id(np.nextafter(0.25, 1)))

    def test_plan_is_cartesian_product_including_zero_lambda(self):
        args = lpips_sweep.parse_args(["--generations", "100", "200", "--shapes", "50",
                                       "--lambdas", "0", "0.25", "0.5", "1", "--plan-only"])
        rows = lpips_sweep.plan(args)
        self.assertEqual(len(rows), 8)
        self.assertEqual(sum(r["runs"] for r in rows), 48)
        self.assertEqual({r["lambda"] for r in rows}, {0, 0.25, 0.5, 1})


HAS_WEIGHTS = (importlib.util.find_spec("torch") is not None and
               importlib.util.find_spec("lpips") is not None and
               (ROOT / "Out/model-cache/hub/checkpoints/alexnet-owt-7be5be79.pth").is_file())


@unittest.skipUnless(HAS_WEIGHTS, "Optional LPIPS dependencies and cached AlexNet weights required")
class HybridIntegrationTests(unittest.TestCase):
    def test_lambda_sweep_matches_endpoints_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "sweep"
            args = ["--output", str(output), "--images", "img/pearl_earring_grayscale.png", "--generations", "3",
                    "--shapes", "2", "--lambdas", "0", "0.5", "1", "--seeds", "0",
                    "--population", "4", "--elite-count", "1", "--width", "64", "--height", "64", "--device", "cpu"]
            with contextlib.redirect_stdout(io.StringIO()):
                lpips_sweep.main(args)
            rows = json.loads((output / "progress.json").read_text())["completed"]
            self.assertEqual({r["lambda"] for r in rows}, {0, 0.5, 1})
            self.assertEqual(len({r["run"] for r in rows}), 3)
            for row in rows:
                weight = row["lambda"]
                self.assertAlmostEqual(row["best_hybrid"], (1-weight)*row["best_rmse"]/255+weight*row["best_lpips"], places=6)
                saved = json.loads((output / "runs" / row["run"] / "best.json").read_text())
                self.assertEqual(saved["loss_metadata"]["lambda"], weight)
            for loss, weight in (("rmse", 0), ("lpips", 1)):
                task = dict(output=str(Path(tmp)/"endpoints"), name=loss, image_id="pearl_earring_grayscale", loss=loss,
                            seed=0, image=str(ROOT / "img/pearl_earring_grayscale.png"), generations=3, population=4,
                            elite_count=1, shapes=2, width=64, height=64, device="cpu")
                endpoint = experiment.run_one(task)
                mixed = next(r for r in rows if r["lambda"] == weight)
                self.assertEqual(endpoint["best_gene_sha256"], mixed["best_gene_sha256"])
                self.assertEqual(endpoint["final_gene_sha256"], mixed["final_gene_sha256"])
            with (output / "aggregate.csv").open(encoding="utf-8-sig", newline="") as stream:
                aggregate = list(csv.DictReader(stream))
            self.assertEqual(len(aggregate), 3)
            self.assertTrue(all(row["n"] == "1" for row in aggregate))
            figures = output / "figures/g_3_shapes_2"
            self.assertTrue((figures / "comparison_pearl_earring_grayscale_best.png").is_file())
            self.assertTrue((figures / "lambda_tradeoff_pearl_earring_grayscale.png").is_file())
            before = [(output / "runs" / r["run"] / "result.json").read_bytes() for r in rows]
            with contextlib.redirect_stdout(io.StringIO()):
                lpips_sweep.main([*args, "--resume"])
            after = [(output / "runs" / r["run"] / "result.json").read_bytes() for r in rows]
            self.assertEqual(before, after)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                lpips_sweep.main([*args, "--resume", "--lambdas", "0", "0.25", "1"])


if __name__ == "__main__":
    unittest.main()
