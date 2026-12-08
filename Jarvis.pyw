#! python3.11
"""Double-click to open the Jarvis desktop and tray on Windows."""

import os
import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    venv = Path(__file__).resolve().parent / ".venv"
    pythonw = venv / "Scripts" / "pythonw.exe"
    if pythonw.is_file() and Path(sys.prefix) != venv and "JARVIS_DESKTOP_RELAUNCHED" not in os.environ:
        subprocess.Popen([str(pythonw), __file__, *sys.argv[1:]],
                         env=os.environ | {"JARVIS_DESKTOP_RELAUNCHED": "1"})
    else:
        from jarvis.qt_app import main

        raise SystemExit(main())
