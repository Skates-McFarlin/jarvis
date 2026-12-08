"""Assemble the Windows desktop release without local state, models, or credentials."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent.parent
TOP_LEVEL = ("Jarvis.pyw", "README.md", "LICENSE", "jarvis.toml", "requirements.txt",
             "requirements-voice.txt", "requirements-wake.txt")
SCRIPTS = ("install-desktop.py", "setup-runtime.ps1", "screen-ocr.ps1",
           "jarvis-settings-test.ps1", "workspace-uia.ps1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    files = [*(ROOT / name for name in TOP_LEVEL),
             *(ROOT / "scripts" / name for name in SCRIPTS),
             ROOT / "docs" / "Windows-Desktop-Setup.md",
             *(file for file in (ROOT / "jarvis").rglob("*") if file.is_file() and "__pycache__" not in file.parts),
             *(file for file in (ROOT / "fixtures").rglob("*") if file.is_file()
               and all(not part.startswith(".") for part in file.relative_to(ROOT).parts))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT).as_posix())
    with ZipFile(args.output) as archive:
        if archive.testzip():
            raise OSError("The Windows release failed the ZIP integrity check.")


if __name__ == "__main__":
    main()
