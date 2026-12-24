"""Files in the user's own folders: nothing outside them, nothing overwritten, nothing done that was not approved."""

import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from jarvis.config import Config, JarvisError
from jarvis.pc_files import PcFiles
from jarvis.tool_schema import ToolError
from tests.baseline import ROOT


class FilesCase(unittest.TestCase):
    def setUp(self):
        self.temp = Path(os.path.realpath(self.enterContext(tempfile.TemporaryDirectory())))
        self.down, self.docs = self.temp / "Downloads", self.temp / "Documents"
        self.bin = self.temp / "bin"
        for folder in (self.down, self.docs, self.bin, self.down / "Jarvis"):
            folder.mkdir()
        self.config = replace(
            Config.load(ROOT / "jarvis.toml"), config_dir=self.down / "Jarvis", state_dir=self.down / "Jarvis" / "state",
            files={"folders": [str(self.down), str(self.docs)]})
        self.files = PcFiles(self.config)

        def to_bin(path):
            shutil.move(path, self.bin / f"{len(list(self.bin.iterdir()))}-{Path(path).name}")

        self.enterContext(patch("jarvis.pc_files.recycle", to_bin))

    def put(self, name, text="x", age_days=0):
        path = self.temp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if age_days:
            when = path.stat().st_mtime - age_days * 86400
            os.utime(path, (when, when))
        return path

    def change(self, *changes, **options):
        return self.files.apply(self.files.plan(list(changes)), "b1", **options)

    def refused(self, code, *changes):
        with self.assertRaises(ToolError) as caught:
            self.files.plan(list(changes))
        self.assertEqual(caught.exception.code, code)
        return str(caught.exception)

    def tree(self):
        return sorted(str(path.relative_to(self.temp)).replace(os.sep, "/") for root in (self.down, self.docs)
                      for path in root.rglob("*") if path.is_file() and "Jarvis" not in path.parts)


class LimitTests(FilesCase):
    def test_paths_outside_the_folders_are_refused(self):
        self.put("secret.txt")
        for path in ("C:/Windows/win.ini", "../secret.txt", "Downloads/../secret.txt", str(self.temp / "secret.txt"),
                     "Downloads/..", "secret.txt", "", "\\\\server\\share\\a.txt", "Downloads2/a.txt",
                     str(self.temp / "Downloads-other" / "a.txt")):
            with self.subTest(path=path):
                with self.assertRaises(ToolError):
                    self.files.read(path)
                with self.assertRaises(ToolError):
                    self.files.plan([{"action": "delete", "path": path}])

    def test_nothing_can_be_moved_out_of_the_folders(self):
        self.put("Downloads/a.txt")
        for target in (str(self.temp), "C:/Windows/Temp", "../x", "Startup"):
            with self.subTest(target=target):
                self.refused("path_denied", {"action": "move", "path": "Downloads/a.txt", "to": target})

    def test_jarvis_itself_is_off_limits(self):
        self.put("Downloads/Jarvis/jarvis.toml")
        self.put("Downloads/Jarvis/state/jarvis.sqlite3")
        self.put("Downloads/other.txt")
        with self.assertRaises(ToolError):
            self.files.read("Downloads/Jarvis/jarvis.toml")
        for change in ({"action": "delete", "path": "Downloads/Jarvis"},
                       {"action": "move", "path": "Downloads/other.txt", "to": "Downloads/Jarvis"},
                       {"action": "delete", "path": "Downloads/Jarvis/state/jarvis.sqlite3"}):
            with self.subTest(change=change):
                self.refused("path_denied", change)
        self.assertNotIn("jarvis.toml", json.dumps(self.files.find(name="jarvis")))

    def test_a_folder_that_holds_jarvis_cannot_be_changed(self):
        config = replace(self.config, config_dir=self.down / "Apps" / "Jarvis")
        (self.down / "Apps" / "Jarvis").mkdir(parents=True)
        self.files = PcFiles(config)
        self.refused("path_denied", {"action": "delete", "path": "Downloads/Apps"})
        self.refused("path_denied", {"action": "rename", "path": "Downloads/Apps", "to": "Old"})

    def test_the_main_folders_themselves_stay(self):
        for action in ({"action": "delete", "path": "Downloads"}, {"action": "rename", "path": "Documents", "to": "D"},
                       {"action": "move", "path": str(self.docs), "to": "Downloads"}):
            with self.subTest(action=action):
                self.refused("path_denied", action)

    def test_links_are_not_followed(self):
        outside = self.temp / "outside"
        outside.mkdir()
        (outside / "private.txt").write_text("private")
        made = subprocess.run(["cmd", "/c", "mklink", "/J", str(self.down / "link"), str(outside)], capture_output=True)
        self.assertEqual(made.returncode, 0)
        self.addCleanup(lambda: os.path.lexists(self.down / "link") and os.rmdir(self.down / "link"))
        with self.assertRaises(ToolError):
            self.files.read("Downloads/link/private.txt")
        self.refused("path_denied", {"action": "delete", "path": "Downloads/link"})
        self.put("Downloads/a.txt")
        self.refused("path_denied", {"action": "move", "path": "Downloads/a.txt", "to": "Downloads/link"})
        self.assertNotIn("private", json.dumps(self.files.find()))

    def test_hidden_and_secret_files_are_left_alone(self):
        self.put("Downloads/.env", "KEY=1")
        self.put("Downloads/id.pem")
        self.put("Documents/passwords.txt")
        hidden = self.put("Downloads/desktop.ini")
        subprocess.run(["attrib", "+h", str(hidden)], check=True)
        for path in ("Downloads/.env", "Downloads/id.pem", "Documents/passwords.txt", "Downloads/desktop.ini"):
            with self.subTest(path=path), self.assertRaises(ToolError):
                self.files.read(path)
        self.refused("path_denied", {"action": "delete", "path": "Downloads/desktop.ini"})
        listed = json.dumps(self.files.find())
        self.assertNotIn(".env", listed)
        self.assertNotIn("desktop.ini", listed)

    def test_bad_names_and_type_changes_are_refused(self):
        self.put("Downloads/a.txt")
        for name in ("con", "a<b", "nul.txt", "...", ".hidden", "x" * 250):
            with self.subTest(name=name):
                self.refused("invalid_arguments", {"action": "rename", "path": "Downloads/a.txt", "to": name})
        self.assertIn("file type", self.refused("invalid_arguments", {
            "action": "rename", "path": "Downloads/a.txt", "to": "a.exe"}))

    def test_the_settings_are_checked_and_can_turn_it_off(self):
        base = (ROOT / "jarvis.toml").read_text(encoding="utf-8")
        path = self.temp / "bad.toml"
        path.write_text(base.replace('folders = ["Desktop"', 'folders = [1, "Desktop"'), encoding="utf-8")
        with self.assertRaises(JarvisError):
            Config.load(path)
        self.assertFalse(PcFiles(replace(self.config, files={"enabled": False})).enabled)


class FindTests(FilesCase):
    def test_find_by_name_kind_age_and_size(self):
        self.put("Downloads/Invoice March.pdf")
        self.put("Downloads/photos/cat.JPG", age_days=40)
        self.put("Documents/big.zip", "x" * 2_000_000)

        def paths(**options):
            return [item["path"] for item in self.files.find(**options)["files"]]

        self.assertEqual(paths(name="march invoice"), ["Downloads/Invoice March.pdf"])
        self.assertEqual(paths(name="*.jpg"), ["Downloads/photos/cat.JPG"])
        self.assertEqual(paths(kind="image", older_than_days=30), ["Downloads/photos/cat.JPG"])
        self.assertEqual(paths(kind="image", changed_within_days=7), [])
        self.assertEqual(paths(larger_than_mb=1), ["Documents/big.zip"])
        self.assertEqual(paths(kind="folder", folder="Downloads"), ["Downloads/photos"])
        self.assertEqual(paths(folder="Downloads", subfolders=False), ["Downloads/Invoice March.pdf"])

    def test_a_long_result_says_how_much_is_missing(self):
        for number in range(12):
            self.put(f"Downloads/{number}.txt")
        found = self.files.find(limit=5)
        self.assertEqual((len(found["files"]), found["matches"], found["not_listed"]), (5, 12, 7))

    def test_a_long_document_is_read_in_parts(self):
        self.put("Documents/long.txt", "a" * 9000 + "END")
        self.assertEqual(self.files.read("Documents/long.txt")["parts"], 2)
        self.assertEqual(self.files.read("documents\\LONG.txt", 2)["source"], "END")


class ChangeTests(FilesCase):
    def test_a_kind_is_sorted_into_a_new_folder(self):
        for name in ("a.jpg", "b.PNG", "c.pdf"):
            self.put(f"Downloads/{name}")
        steps = self.files.plan([{"action": "move", "path": "Downloads", "kind": "image", "to": "Documents/Photos/New"}])
        summary, details = self.files.describe(steps)
        self.assertEqual(summary, "Move 2 files and create 2 folders")
        self.assertIn("Move  Downloads/a.jpg  →  Documents/Photos/New/a.jpg", details)
        self.assertEqual(self.tree(), ["Downloads/a.jpg", "Downloads/b.PNG", "Downloads/c.pdf"])  # Nothing yet.
        self.assertEqual(self.files.apply(steps, "b1")["done"], 4)
        self.assertEqual(self.tree(), ["Documents/Photos/New/a.jpg", "Documents/Photos/New/b.PNG", "Downloads/c.pdf"])

    def test_nothing_is_ever_overwritten(self):
        self.put("Downloads/a.txt", "new")
        self.put("Downloads/sub/a.txt", "newer")
        self.put("Documents/a.txt", "old")
        self.change({"action": "move", "path": "Downloads/a.txt", "to": "Documents"},
                    {"action": "copy", "path": "Downloads/sub/a.txt", "to": "Documents"})
        self.assertEqual((self.docs / "a.txt").read_text(), "old")
        self.assertEqual((self.docs / "a (2).txt").read_text(), "new")
        self.assertEqual((self.docs / "a (3).txt").read_text(), "newer")

    def test_a_file_that_appears_after_approval_is_not_overwritten(self):
        self.put("Downloads/a.txt", "new")
        steps = self.files.plan([{"action": "move", "path": "Downloads/a.txt", "to": "Documents"}])
        self.put("Documents/a.txt", "old")
        result = self.files.apply(steps, "b1")
        self.assertEqual((result["done"], len(result["failed"])), (0, 1))
        self.assertEqual((self.docs / "a.txt").read_text(), "old")
        self.assertEqual((self.down / "a.txt").read_text(), "new")

    def test_a_file_that_changed_after_approval_is_left_alone(self):
        for action in ({"action": "delete"}, {"action": "move", "to": "Documents"}):
            with self.subTest(action=action):
                self.put("Downloads/a.txt", "short")
                steps = self.files.plan([{"path": "Downloads/a.txt", **action}])
                self.put("Downloads/a.txt", "something longer")
                self.assertEqual(len(self.files.apply(steps, "b1")["failed"]), 1)
                self.assertTrue((self.down / "a.txt").exists())

    def test_a_folder_swapped_for_a_link_after_approval_is_refused(self):
        self.put("Downloads/a.txt")
        (self.docs / "Target").mkdir()
        outside = self.temp / "outside"
        outside.mkdir()
        steps = self.files.plan([{"action": "move", "path": "Downloads/a.txt", "to": "Documents/Target"}])
        (self.docs / "Target").rmdir()
        subprocess.run(["cmd", "/c", "mklink", "/J", str(self.docs / "Target"), str(outside)], check=True, capture_output=True)
        self.addCleanup(os.rmdir, self.docs / "Target")
        self.assertEqual(len(self.files.apply(steps, "b1")["failed"]), 1)
        self.assertEqual(list(outside.iterdir()), [])

    def test_deleted_files_go_to_the_recycle_bin(self):
        self.put("Downloads/a.txt", "keep me")
        self.change({"action": "delete", "path": "Downloads/a.txt"})
        self.assertEqual([path.read_text() for path in self.bin.iterdir()], ["keep me"])

    def test_deleting_a_folder_says_what_is_in_it(self):
        self.put("Downloads/old/a.txt")
        self.put("Downloads/old/sub/b.txt")
        steps = self.files.plan([{"action": "delete", "path": "Downloads/old"}])
        self.assertIn("folder with 2 files", self.files.describe(steps)[1])

    def test_rename_by_pattern(self):
        for number, name in enumerate(("IMG_2.jpg", "IMG_1.jpg")):
            path = self.put(f"Downloads/{name}")
            os.utime(path, (1_700_000_000 + number * 86400,) * 2)
        self.change({"action": "rename", "path": "Downloads/*.jpg", "to": "{date} trip"})
        self.assertEqual(self.tree(), ["Downloads/2023-11-14 trip.jpg", "Downloads/2023-11-15 trip.jpg"])

    def test_a_photo_uses_the_date_it_was_taken(self):
        from PIL import Image

        exif = Image.Exif()
        exif[306] = "2020:02:03 04:05:06"
        Image.new("RGB", (2, 2)).save(self.down / "p.jpg", exif=exif)
        self.change({"action": "rename", "path": "Downloads/p.jpg", "to": "{date} {time}"})
        self.assertEqual(self.tree(), ["Downloads/2020-02-03 04.05.06.jpg"])

    def test_two_files_can_swap_names_only_through_free_names(self):
        self.put("Downloads/a.txt", "A")
        self.put("Downloads/b.txt", "B")
        self.change({"action": "rename", "path": "Downloads/a.txt", "to": "b"},
                    {"action": "rename", "path": "Downloads/b.txt", "to": "c"})
        self.assertEqual(sorted(path.read_text() for path in self.down.glob("*.txt")), ["A", "B"])

    def test_a_new_text_file_is_written_once_and_shown_in_full(self):
        steps = self.files.plan([{"action": "create_file", "path": "Documents/Notes/ideas.md", "content": "- one\n"}])
        self.assertIn("- one", self.files.describe(steps)[1])
        self.files.apply(steps, "b1")
        self.assertEqual((self.docs / "Notes" / "ideas.md").read_text(), "- one\n")
        self.assertNotIn("- one", self.files.journal.read_text(encoding="utf-8"))
        self.files.undo(*self.files.plan_undo())
        self.assertEqual(self.tree(), [])
        for path in ("Documents/run.bat", "Documents/a.html", "Documents/.env"):
            with self.subTest(path=path), self.assertRaises(ToolError):
                self.files.plan([{"action": "create_file", "path": path, "content": "x"}])

    def test_too_many_changes_and_double_changes_are_refused(self):
        for number in range(301):
            self.put(f"Downloads/{number}.txt")
        self.refused("too_many", {"action": "delete", "path": "Downloads/*"})
        self.refused("invalid_arguments", {"action": "delete", "path": "Downloads/1.txt"},
                     {"action": "move", "path": "Downloads/1.txt", "to": "Documents"})
        self.refused("invalid_arguments", {"action": "erase", "path": "Downloads/1.txt"})
        self.refused("not_found", {"action": "delete", "path": "Downloads/none.txt"})

    def test_a_folder_cannot_go_inside_itself(self):
        self.put("Downloads/a/x.txt")
        self.refused("invalid_arguments", {"action": "move", "path": "Downloads/a", "to": "Downloads/a/b"})

    def test_stop_ends_between_files(self):
        for number in range(4):
            self.put(f"Downloads/{number}.txt")
        stop = threading.Event()
        steps = self.files.plan([{"action": "delete", "path": "Downloads/*"}])
        make = self.files._make
        with patch.object(self.files, "_make", side_effect=lambda step: (make(step), stop.set())[0]):
            result = self.files.apply(steps, "b1", cancel=stop)
        self.assertEqual((result["done"], result["stopped_before"]), (1, 3))


class UndoTests(FilesCase):
    def undo(self):
        return self.files.undo(*self.files.plan_undo())

    def test_moves_renames_copies_and_new_folders_are_taken_back(self):
        for name in ("a.txt", "b.txt", "c.txt"):
            self.put(f"Downloads/{name}", name)
        before = self.tree()
        self.change({"action": "move", "path": "Downloads/a.txt", "to": "Documents/New"},
                    {"action": "rename", "path": "Downloads/b.txt", "to": "z"},
                    {"action": "copy", "path": "Downloads/c.txt", "to": "Documents"})
        self.assertNotEqual(self.tree(), before)
        result = self.undo()
        self.assertEqual(result["folders"], ["Removed the empty folder Documents/New."])
        self.assertEqual(self.tree(), before)
        self.assertFalse((self.docs / "New").exists())
        with self.assertRaises(ToolError):
            self.files.plan_undo()

    def test_a_deleted_file_is_named_and_a_changed_one_stays(self):
        self.put("Downloads/a.txt")
        self.put("Downloads/b.txt")
        self.put("Downloads/c.txt")
        self.change({"action": "delete", "path": "Downloads/a.txt"},
                    {"action": "move", "path": "Downloads/b.txt", "to": "Documents"},
                    {"action": "move", "path": "Downloads/c.txt", "to": "Documents"})
        self.put("Documents/b.txt", "edited since")
        result = self.undo()
        self.assertIn("Recycle Bin", " ".join(result["not_undone"]))
        self.assertEqual((self.docs / "b.txt").read_text(), "edited since")
        self.assertTrue((self.down / "c.txt").exists())

    def test_what_finished_before_a_crash_is_known(self):
        self.put("Downloads/a.txt")
        self.put("Downloads/b.txt")
        steps = self.files.plan([{"action": "move", "path": "Downloads/*", "to": "Documents"}])
        make, count = self.files._make, []

        def crash_second(step):
            count.append(step)
            if len(count) == 2:
                raise KeyboardInterrupt
            return make(step)

        with patch.object(self.files, "_make", side_effect=crash_second), self.assertRaises(KeyboardInterrupt):
            self.files.apply(steps, "b7")
        self.assertEqual(len(self.files.recorded("b7")), 1)
        self.assertIsNone(self.files.recorded("b8"))


if __name__ == "__main__":
    unittest.main()
