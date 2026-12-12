"""Validate the manual Antigravity handoff through the command line."""

import json
import tempfile
import unittest
from pathlib import Path

from jarvis.config import Config, JarvisError
from jarvis.handoff import export_spec, validate_export
from tests.baseline import ROOT, fixture_config, invoke


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config_path = fixture_config(self.root, "http://127.0.0.1:8080")
        self.config = Config.load(self.config_path)
        self.source = self.root / "input.json"
        self.input = json.loads((ROOT / "fixtures" / "spec.json").read_text(encoding="utf-8"))
        self.approved = self.root / "approved.md"
        self.approved.write_text("Fixture evidence.", encoding="utf-8")
        self.input["approved_inputs"] = ["approved.md"]

    def write(self):
        self.source.write_text(json.dumps(self.input), encoding="utf-8")
        return self.source

    def test_cli_round_trip_binds_project_scope_ids_and_input_hashes(self):
        receipt = json.loads(invoke(self.config_path, "spec", "export", str(self.write())))
        folder = Path(receipt["bundle"])
        self.assertEqual(folder.parent, self.root / "docs" / "specs")
        manifest = json.loads(invoke(self.config_path, "spec", "verify", str(folder)))
        markdown = (folder / "spec.md").read_text(encoding="utf-8")
        self.assertEqual(receipt["state"], "prepared")
        self.assertEqual(manifest["execution"], "manual-review")
        self.assertEqual(manifest["job_id"], folder.name)
        self.assertEqual(manifest["specification"], self.input)
        self.assertIn("## Acceptance criteria", markdown)
        self.assertIn("**AC-2**", markdown)
        self.assertNotIn(self.approved.read_text(encoding="utf-8"), markdown)

    def test_bad_specs_fail_before_publishing(self):
        valid = self.input.copy()
        cases = ({"acceptance": []}, {"acceptance": self.input["acceptance"] * 2},
                 {"approved_inputs": ["../outside.md"]}, {"edit_scope": ["C:/Windows"]},
                 {"approved_inputs": ["missing.md"]}, {"run": True},
                 {"objective": "An objective\n# Forged heading"})
        for patch_fields in cases:
            with self.subTest(fields=patch_fields):
                self.input = valid | patch_fields
                with self.assertRaises(JarvisError):
                    export_spec(self.config, self.write())
        self.assertFalse((self.root / "docs").exists())

    def test_tampered_markdown_and_changed_input_fail_verification(self):
        published = export_spec(self.config, self.write())
        markdown = published / "spec.md"
        saved = markdown.read_bytes()
        markdown.write_bytes(saved + b"\n")
        with self.assertRaisesRegex(JarvisError, "does not match"):
            validate_export(self.config, published)
        markdown.write_bytes(saved)
        self.approved.write_text("New evidence.", encoding="utf-8")
        with self.assertRaisesRegex(JarvisError, "approved input changed"):
            validate_export(self.config, published)


if __name__ == "__main__":
    unittest.main()
