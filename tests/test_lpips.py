import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import experiment
import sample
from lpips_loss import LPIPSLoss


class BatchEvaluationTests(unittest.TestCase):
    def test_batch_preserves_scalar_rankings(self):
        ga = object.__new__(sample.triangleGA)
        ga.w_aim = ga.h_aim = 16
        ga.Population = 5
        ga.img = np.full((16, 16, 3), 50, dtype=np.uint8)
        genes = np.random.default_rng(0).random((5, 9)).tolist()
        base = np.full_like(ga.img, 128)
        ga.loss_func = sample.loss_mae
        expected = ga.eval_func(genes, base)

        class BatchMAE:
            def batch(self, target, images):
                return np.array([sample.loss_mae(target, image) for image in images])

        ga.loss_func = BatchMAE()
        self.assertEqual(expected, ga.eval_func(genes, base))


HAS_WEIGHTS = (importlib.util.find_spec("torch") is not None and
               importlib.util.find_spec("lpips") is not None and
               (ROOT / "Out/model-cache/hub/checkpoints/alexnet-owt-7be5be79.pth").is_file())


@unittest.skipUnless(HAS_WEIGHTS, "LPIPS optional dependencies and cached AlexNet weights required")
class LPIPSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loss = LPIPSLoss(device="cpu", batch_size=3)
        cls.target = cv2.resize(cv2.cvtColor(cv2.imread(str(ROOT / "img/pearl_earring.jpg")),
                                           cv2.COLOR_BGR2RGB), (100, 100))

    def test_cache_chunks_and_official_forward_agree(self):
        loss, target = self.loss, self.target
        images = np.stack([target, np.flip(target, axis=1), target // 2])
        with loss.torch.inference_mode():
            expected = loss.model(loss.tensor(np.repeat(target[None], 3, axis=0)),
                                  loss.tensor(images)).flatten().cpu().numpy()
        for batch_size in (1, 2, 50):
            loss.batch_size = batch_size
            np.testing.assert_allclose(loss.batch(target, images), expected, atol=2e-6, rtol=2e-5)
        self.assertAlmostEqual(loss(target, target), 0, places=6)
        changed = np.flip(target, axis=0).copy()
        self.assertAlmostEqual(loss(changed, changed), 0, places=6)
        self.assertTrue(np.array_equal(loss._reference, changed))
        with self.assertRaises(ValueError):
            loss.batch(target, images[:, :50])

    def test_lpips_ga_saves_reproducible_objective_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = ["lpips", 3, 4, 1, 6, 3, 100, 100, "img/pearl_earring.jpg", 3, False]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                sample.triangleGA(settings, loss=self.loss, seed=0, output_root=tmp).Start_GA()
            path = Path(tmp) / "lpips/1/3.json"
            record = json.loads(path.read_text())
            approx = experiment.render(record["genes"], 100, 100)
            self.assertAlmostEqual(record["diff"], self.loss(self.target, approx), places=6)
            self.assertEqual(record["loss"], "lpips")
            self.assertEqual(record["loss_metadata"]["net"], "alex")
            self.assertEqual(record["seed"], 0)

    def test_experiment_compares_all_solutions_with_lpips(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "experiment"
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.main(["--output", str(out), "--images", "img/pearl_earring.jpg",
                                 "--losses", "rmse", "mae", "lpips", "--seeds", "0",
                                 "--generations", "3", "--population", "4", "--elite-count", "1",
                                 "--shapes", "3", "--width", "100", "--height", "100", "--device", "cpu"])
            rows = json.loads((out / "progress.json").read_text())["completed"]
            self.assertEqual(len(rows), 3)
            self.assertTrue(all("best_lpips" in r and "final_lpips" in r for r in rows))
            self.assertTrue(all(r["lpips_metadata"]["net"] == "alex" for r in rows))
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["workers"], 1)
            self.assertEqual(manifest["status"], "complete")
            self.assertIn("lpips_loss.py", manifest["source_sha256"])


if __name__ == "__main__":
    unittest.main()
