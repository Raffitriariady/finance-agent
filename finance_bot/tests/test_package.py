import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
import hashlib

import package


class PackageTests(unittest.TestCase):
    def test_allowlist_excludes_runtime_private_and_research_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in package.FILES:
                target = root/name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("synthetic code or template", encoding="utf-8")
            for name in (".env", "models.json", "data/private.db", "logs/raw.log", "skripsi/private.docx"):
                target = root/name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("synthetic secret that must never enter package", encoding="utf-8")
            with patch.object(package, "ROOT", root):
                output = package.build(root/"release.zip")
            with ZipFile(output) as archive:
                names = archive.namelist()
                self.assertEqual(set(names), set(package.FILES)|{"PACKAGE_MANIFEST.json"})
                manifest = json.loads(archive.read("PACKAGE_MANIFEST.json"))
                for name, expected in manifest["files_sha256"].items():
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), expected)
                self.assertNotIn(".env", names)
                self.assertNotIn("models.json", names)
                self.assertFalse(any(n.startswith(("data/", "logs/", "skripsi/")) for n in names))
            with patch.object(package, "ROOT", root), self.assertRaises(FileExistsError):
                package.build(output)

    def test_every_release_file_exists(self):
        for name in package.FILES:
            self.assertTrue((package.ROOT/name).is_file(), name)

    def test_application_imports_only_own_package_and_dependencies(self):
        forbidden = {"tools", "agent", "receipt_experiment", "benchmark_performance"}
        for path in (package.ROOT/"finbot").glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertTrue(all(alias.name.split(".")[0] not in forbidden for alias in node.names), path.name)
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden, path.name)

    def test_pinned_model_sources_are_the_expected_pair(self):
        config = json.loads((package.ROOT/"models.example.json").read_text(encoding="utf-8"))
        self.assertEqual(config["expected_build"], 12774)
        self.assertEqual(config["expected_commit"], "171527522")
        self.assertEqual(config["models"]["vision"]["alias"], "FT")
        self.assertEqual(config["models"]["text"]["alias"], "Q")
        self.assertIn("qwen3vl-4b-receipt-extraction", config["models"]["vision"]["repo"])
        self.assertIn("Qwen3.5-4B", config["models"]["text"]["repo"])
        self.assertEqual(config["models"]["vision"]["sha256"],
                         "0cbec80fef3f4653846a27e932cdf1838b4b23f57ac9ecad8377062d4f3d007b")
        self.assertEqual(config["models"]["text"]["sha256"],
                         "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4")
