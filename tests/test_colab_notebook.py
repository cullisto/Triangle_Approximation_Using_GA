import ast
import base64
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ColabNotebookTests(unittest.TestCase):
    def test_executable_cells_and_embedded_project_match(self):
        for filename in ("lpips_colab.ipynb", "lpips_sweep_colab.ipynb", "hybrid_sweep_colab.ipynb"):
            with self.subTest(filename=filename):
                self.check_notebook(filename)

    def check_notebook(self, filename):
        notebook = json.loads((ROOT / "notebooks" / filename).read_text(encoding="utf-8"))
        embedded = {}
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            if source.lstrip().startswith("%"):
                continue
            tree = ast.parse(source, filename=f"cell_{index}")
            for statement in tree.body:
                if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                    target = statement.targets[0]
                    if isinstance(target, ast.Name) and target.id in ("sources", "images", "bundled_sha256", "RUN_PILOT", "RUN_FULL",
                                                                     "GENERATION_COUNTS", "TRIANGLE_COUNTS", "SEEDS", "IMAGES", "DEVICE", "REMEASURE", "LAMBDAS",
                                                                     "OPERATORS", "SHAPE_MODE"):
                        embedded[target.id] = ast.literal_eval(statement.value)
        for path, source in embedded["sources"].items():
            self.assertEqual(source, (ROOT / path).read_text(encoding="utf-8"))
            ast.parse(source, filename=path)
            self.assertEqual(hashlib.sha256(source.encode("utf-8")).hexdigest(), embedded["bundled_sha256"][path])
        for path, encoded in embedded["images"].items():
            data = base64.b64decode(encoded)
            self.assertEqual(data, (ROOT / path).read_bytes())
            self.assertEqual(hashlib.sha256(data).hexdigest(), embedded["bundled_sha256"][path])
        if filename == "lpips_colab.ipynb":
            self.assertFalse(embedded["RUN_PILOT"])
            self.assertFalse(embedded["RUN_FULL"])
        else:
            count = len(embedded["GENERATION_COUNTS"]) * len(embedded["TRIANGLE_COUNTS"]) * len(embedded["SEEDS"]) * len(embedded["IMAGES"])
            if filename == "hybrid_sweep_colab.ipynb":
                self.assertEqual(embedded["LAMBDAS"], [0, 0.25, 0.5, 1])
                self.assertEqual(count * len(embedded["LAMBDAS"]), 12)
            else:
                self.assertEqual(count, 24)
            self.assertEqual(embedded["DEVICE"], "cuda")
            self.assertFalse(embedded["REMEASURE"])
            self.assertEqual(embedded["OPERATORS"], "improved")
            self.assertEqual(embedded["SHAPE_MODE"], "triangle")


if __name__ == "__main__":
    unittest.main()
