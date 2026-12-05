import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import experiment
import sample


class ExperimentTests(unittest.TestCase):
    def task(self, output, name, loss="rmse", seed=7):
        return dict(output=str(output), name=name, image_id="pearl_earring", loss=loss, seed=seed,
                    image=str(Path(sample.ROOT_DIR) / "img/pearl_earring.jpg"), generations=4,
                    population=5, elite_count=1, shapes=4, width=16, height=16)

    def test_matched_seeds_and_observed_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = experiment.run_one(self.task(tmp, "first"))
            b = experiment.run_one(self.task(tmp, "repeat"))
            c = experiment.run_one(self.task(tmp, "squared", loss="mse"))
            d = experiment.run_one(self.task(tmp, "different", seed=8))
            self.assertEqual(a["best_gene_sha256"], b["best_gene_sha256"])
            self.assertEqual(a["final_gene_sha256"], b["final_gene_sha256"])
            self.assertEqual(a["best_gene_sha256"], c["best_gene_sha256"])
            self.assertNotEqual(a["best_gene_sha256"], d["best_gene_sha256"])
            self.assertAlmostEqual(a["best_rmse"] ** 2, a["best_mse"])
            history = json.loads((Path(tmp) / "runs/first/history.json").read_text())
            self.assertEqual(a["best_rmse"], min(r["objective"] for r in history))
            self.assertLessEqual(a["best_rmse"], a["final_rmse"])
            for generation in range(1, 5):
                def genes(name):
                    return json.loads((Path(tmp) / f"raw/{name}/1/{generation}.json").read_text())["genes"]
                self.assertEqual(genes("first"), genes("repeat"))
                self.assertEqual(genes("first"), genes("squared"))

    def test_batch_artifacts_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "experiment"
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.main(["--output", str(out), "--images", "img/pearl_earring.jpg",
                                 "--seeds", "0", "1", "--generations", "3", "--population", "4",
                                 "--elite-count", "1", "--shapes", "3", "--width", "12", "--height", "12",
                                 "--workers", "2"])
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(len(json.loads((out / "progress.json").read_text())["completed"]), 6)
            checks = json.loads((out / "rmse_mse_checks.json").read_text())
            self.assertTrue(all(c["all_generation_genes_identical"] and c["objective_relation_holds"] for c in checks))
            for filename in ("summary.csv", "aggregate.csv", "comparison_pearl_earring_best.png",
                             "comparison_pearl_earring_final.png", "convergence_pearl_earring.png"):
                self.assertGreater((out / filename).stat().st_size, 0)
            with self.assertRaises(FileExistsError):
                experiment.main(["--output", str(out)])
            raw_path = out / "raw/pearl_earring/rmse/seed_0/1/3.json"
            before = raw_path.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.main(["--report-only", str(out)])
            self.assertEqual(before, raw_path.read_bytes())
            refreshed = json.loads((out / "manifest.json").read_text())
            self.assertIn("report_generation", refreshed)

    def test_new_run_does_not_inherit_total_generations(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self.task(tmp, "restart")
            settings = ["restart", 4, 5, 1, 6, 3, 16, 16, task["image"], 4, False]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                sample.triangleGA(settings, seed=7, output_root=tmp).Start_GA()
                sample.triangleGA(settings, seed=7, output_root=tmp).Start_GA()
                settings[-1] = True
                sample.triangleGA(settings, seed=7, output_root=tmp).Start_GA()
            for run, total in (("1", 4), ("2", 4), ("3", 8)):
                data = json.loads((Path(tmp) / "restart" / run / "4.json").read_text())
                self.assertEqual(data["TotalGen"], total)
                self.assertEqual(data["seed"], 7)

    def test_cli_rejects_invalid_conditions(self):
        for args in (["--seeds", "0", "0"], ["--seeds", "-1"], ["--shapes", "0"],
                     ["--elite-count", "0"], ["--images", "img/missing.jpg"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    experiment.parse_args(args)
        for args in (["--seed", "-1"], ["--width", "0"], ["--elite-count", "0"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    sample.parse_args(args)


if __name__ == "__main__":
    unittest.main()
