import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from ctypes import wintypes
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

from jarvis.config import JarvisError
from jarvis.core import section_evidence
from jarvis.knowledge import Knowledge, document_sections
from jarvis.knowledge_watch import KnowledgeSync
from jarvis.state import State
from jarvis.tool_io import win_api


REPO = Path(__file__).resolve().parent.parent


def pdf_fixture(path, *, encrypted=False, scanned=False):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    page = writer.add_blank_page(width=200, height=200)
    stream = DecodedStreamObject()
    if scanned:
        image = DecodedStreamObject()
        image.set_data(b"\x7f")
        image.update({NameObject("/Subtype"): NameObject("/Image"), NameObject("/Width"): NumberObject(1),
                      NameObject("/Height"): NumberObject(1), NameObject("/BitsPerComponent"): NumberObject(8),
                      NameObject("/ColorSpace"): NameObject("/DeviceGray")})
        key, resources = "/XObject", {NameObject("/Im1"): writer._add_object(image)}
        stream.set_data(b"q 100 0 0 100 0 0 cm /Im1 Do Q")
    else:
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        key, resources = "/Font", {NameObject("/F1"): font}
        stream.set_data(b"BT /F1 12 Tf 10 100 Td (Lighthouse interval is seventeen days.) Tj ET")
    page[NameObject("/Resources")] = DictionaryObject({NameObject(key): DictionaryObject(resources)})
    page[NameObject("/Contents")] = writer._add_object(stream)
    if encrypted:
        writer.encrypt("fixture-only")
    writer.write(path)


def word_fixture(path):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as file:
        file.writestr("[Content_Types].xml", """<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
          <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
          <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
        </Types>""")
        file.writestr("_rels/.rels", """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
          <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
        </Relationships>""")
        file.writestr("word/document.xml", """<?xml version="1.0"?>
          <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
            <w:p><w:r><w:t>Opening remarks</w:t></w:r></w:p>
            <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Equipment</w:t></w:r></w:p>
            <w:p><w:r><w:t>Thermocouple calibration is due on Friday.</w:t></w:r></w:p>
            <w:tbl><w:tr>
              <w:tc><w:p><w:r><w:t>Replacement battery</w:t></w:r></w:p></w:tc>
              <w:tc><w:p><w:r><w:t>Specification: lithium</w:t></w:r></w:p></w:tc>
            </w:tr></w:tbl>
          </w:body></w:document>""")


@unittest.skipUnless(os.name == "nt", "The desktop index uses Windows file handles.")
class DesktopIndexTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.base / "sources"
        self.root.mkdir()
        self.db_path = self.base / "state" / "jarvis.sqlite3"
        self.knowledge = Knowledge(State(self.db_path, "one"))

    def evidence(self, query, knowledge=None):
        k = knowledge or self.knowledge
        with k.state.transaction("BEGIN") as db:
            return section_evidence(k.search(db, query))

    def wait_for(self, predicate, seconds=8):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        self.fail("The expected background indexing state did not appear.")

    def worker(self, knowledge=None, **intervals):
        worker = KnowledgeSync(knowledge or self.knowledge, self.root, debounce=0.15, **intervals)
        worker.start()
        self.addCleanup(self.stop_worker, worker)
        return worker

    def stop_worker(self, worker):
        worker.close()
        worker.thread.join(10)
        self.assertFalse(worker.thread.is_alive())

    def test_mixed_formats_locations_diagnostics_and_hash_reuse(self):
        pdf_fixture(self.root / "guide.pdf")
        pdf_fixture(self.root / "scan.pdf", scanned=True)
        pdf_fixture(self.root / "protected.pdf", encrypted=True)
        word_fixture(self.root / "notes.docx")
        (self.root / "broken.pdf").write_bytes(b"%PDF-this-is-not-a-document")
        (self.root / "old.doc").write_bytes(b"legacy")
        (self.root / "data.bin").write_bytes(b"unknown")
        (self.root / "readme.md").write_text("# Forecast\nRhubarb forecast brief", encoding="utf-8")
        (self.root / "reminder.txt").write_text("Sundial reminder", encoding="utf-8")

        result = self.knowledge.sync(self.root, select=True)
        self.assertEqual(result["status"], "warnings")
        self.assertEqual({item["path"]: item["code"] for item in result["issues"]},
                         {"scan.pdf": "needs_ocr", "protected.pdf": "encrypted", "broken.pdf": "corrupt",
                          "old.doc": "legacy_doc", "data.bin": "unsupported"})
        self.assertEqual(self.knowledge.status()["document_count"], 4)
        pdf = self.evidence("lighthouse")["D1"]
        self.assertEqual((pdf["path"], pdf["location"]), ("guide.pdf", "page 2"))
        self.assertNotIn("lines", pdf)
        word = self.evidence("thermocouple")["D1"]
        self.assertEqual((word["section"], word["location"]), ("Equipment", "paragraph 3"))
        table = self.evidence("lithium")["D1"]
        self.assertEqual(table["location"], "table 1, row 1")
        self.assertIn("Replacement battery", table["text"])
        self.assertEqual(self.evidence("rhubarb")["D1"]["lines"], [2, 2])
        self.assertEqual(self.evidence("sundial")["D1"]["lines"], [1, 1])
        with patch("jarvis.knowledge.document_sections", side_effect=AssertionError("unchanged bytes were parsed")):
            repeat = self.knowledge.sync()
        self.assertEqual(repeat["issues"], result["issues"])
        self.assertEqual(repeat["unchanged"], 7)
        with self.assertRaisesRegex(JarvisError, "Folder unavailable"):
            self.knowledge.sync(self.base / "missing", select=True)
        # A pending change of folder replaces scan diagnostics. Returning to the
        # indexed folder should still recover warnings for unchanged documents.
        self.assertEqual(self.knowledge.sync(self.root, select=True)["issues"], result["issues"])

    def test_watcher_handles_nested_add_edit_replace_rename_delete_and_restart(self):
        nested = self.root / "nested"
        nested.mkdir()
        worker = self.worker(period=90)
        self.wait_for(lambda: self.knowledge.status(self.root)["status"] == "ready")
        source = nested / "original.txt"
        source.write_text("birch", encoding="utf-8")
        self.wait_for(lambda: self.evidence("birch"))
        source.write_text("cedar", encoding="utf-8")
        self.wait_for(lambda: self.evidence("cedar") and not self.evidence("birch"))
        temp = nested / "replace.tmp"
        temp.write_text("hemlock", encoding="utf-8")
        temp.replace(source)
        self.wait_for(lambda: self.evidence("hemlock") and not self.evidence("cedar"))
        renamed = nested / "renamed.txt"
        source.rename(renamed)
        self.wait_for(lambda: self.evidence("hemlock").get("D1", {}).get("path") == "nested/renamed.txt")
        renamed.unlink()
        self.wait_for(lambda: not self.evidence("hemlock"))
        self.stop_worker(worker)
        word_fixture(nested / "offline.docx")
        restarted = Knowledge(State(self.db_path, "one"))
        self.worker(restarted, period=90)
        self.wait_for(lambda: self.evidence("thermocouple", restarted))

    def test_periodic_reconciliation_recovers_when_notifications_are_unavailable(self):
        with patch("jarvis.knowledge_watch.DirectoryWatch", side_effect=OSError("notifications unavailable")):
            worker = self.worker(period=0.25)
            self.wait_for(lambda: self.knowledge.status(self.root)["status"] == "ready")
            (self.root / "missed.txt").write_text("snapdragon", encoding="utf-8")
            self.wait_for(lambda: self.evidence("snapdragon"))
            self.stop_worker(worker)

    def test_unavailable_selection_preserves_previous_snapshot_and_cli_recovers(self):
        (self.root / "same.txt").write_text("original fennel", encoding="utf-8")
        other = Knowledge(State(self.db_path, "two"))
        other.sync(self.root, select=True)
        self.knowledge.sync(self.root, select=True)
        last_success = self.knowledge.status()["last_success"]
        target = self.base / "target"
        with self.assertRaisesRegex(JarvisError, "Folder unavailable"):
            self.knowledge.sync(target, select=True)
        unavailable = Knowledge(State(self.db_path, "one"))
        self.assertEqual(unavailable.status()["selected_root"], str(target))
        self.assertEqual(unavailable.status()["indexed_root"], str(self.root))
        self.assertEqual(unavailable.status()["last_success"], last_success)
        self.assertTrue(self.evidence("fennel", unavailable))
        target.mkdir()
        (target / "same.txt").write_text("replacement oregano", encoding="utf-8")
        config = self.base / "project.toml"
        config.write_text((REPO / "jarvis.toml").read_text(encoding="utf-8")
                          .replace('state_dir = ".jarvis"', 'state_dir = "state"')
                          .replace('project = "jarvis"', 'project = "one"')
                          + '\n[knowledge]\nsource_root = "sources"\n', encoding="utf-8")
        args = [sys.executable, "-X", "utf8", "-m", "jarvis", "--config", str(config), "knowledge"]
        subprocess.check_output([*args, "sync"], cwd=REPO, encoding="utf-8")
        self.assertEqual(json.loads(subprocess.check_output([*args, "search", "oregano"], cwd=REPO,
                                                           encoding="utf-8"))["D1"]["path"], "same.txt")
        self.assertFalse(self.evidence("fennel"))
        self.assertTrue(self.evidence("fennel", other))
        self.assertFalse(self.evidence("oregano", other))

    def test_temporarily_locked_file_keeps_last_good_text_while_valid_file_indexes(self):
        source = self.root / "saving.txt"
        source.write_text("previous jasmine", encoding="utf-8")
        self.knowledge.sync(self.root, select=True)
        source.write_text("updated marigold", encoding="utf-8")
        (self.root / "valid.txt").write_text("independent rosemary", encoding="utf-8")
        create = win_api("kernel32", "CreateFileW", wintypes.HANDLE, wintypes.LPCWSTR, wintypes.DWORD,
                         wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
        close = win_api("kernel32", "CloseHandle", wintypes.BOOL, wintypes.HANDLE)
        handle = create(str(source), 0x40000000, 0, None, 3, 0, None)
        self.assertNotEqual(handle, ctypes.c_void_p(-1).value)
        try:
            self.worker(period=60, retry_base=0.15)
            self.wait_for(lambda: self.knowledge.status()["status"] == "retrying")
            self.assertEqual(self.knowledge.status()["issues"][0]["code"], "busy")
            self.assertTrue(self.evidence("jasmine"))
            self.assertTrue(self.evidence("rosemary"))
            self.assertFalse(self.evidence("marigold"))
        finally:
            close(handle)
        self.wait_for(lambda: self.evidence("marigold") and not self.evidence("jasmine"))
        self.assertEqual(self.knowledge.status()["status"], "ready")

    def test_readers_see_complete_snapshots_and_same_project_syncs_serialize(self):
        old = self.root / "sample.txt"
        old.write_text("chamomile", encoding="utf-8")
        self.knowledge.sync(self.root)
        target = self.base / "new"
        target.mkdir()
        (target / old.name).write_text("coriander", encoding="utf-8")
        parsing, release, manual_done = Event(), Event(), Event()
        errors = []

        def parse(path, data, *, stop=None):
            if b"coriander" in data:
                parsing.set()
                if not release.wait(5):
                    raise AssertionError("Indexing test failed to release the parser.")
            return document_sections(path, data, stop=stop)

        def sync(*args, done=None, **kwargs):
            try:
                self.knowledge.sync(*args, **kwargs)
            except Exception as exc:
                errors.append(exc)
            finally:
                if done is not None:
                    done.set()

        with patch("jarvis.knowledge.document_sections", side_effect=parse):
            selecting = Thread(target=sync, args=(target,), kwargs={"select": True})
            selecting.start()
            try:
                self.assertTrue(parsing.wait(4))
                manual = Thread(target=sync, args=(self.root,), kwargs={"done": manual_done})
                manual.start()
                self.assertFalse(manual_done.wait(0.2))
                self.assertTrue(self.evidence("chamomile"))
                self.assertFalse(self.evidence("coriander"))
            finally:
                release.set()
                selecting.join(5)
            manual.join(5)
        self.assertTrue(manual_done.is_set())
        self.assertEqual(errors, [])
        self.assertFalse(self.evidence("chamomile"))
        self.assertTrue(self.evidence("coriander"))
