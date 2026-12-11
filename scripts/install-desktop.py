"""Install the pinned desktop dependencies and create per-user Windows shortcuts."""

import argparse
import ctypes as ct
import subprocess
import sys
import uuid
from ctypes import wintypes as win
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
ICON = ROOT / "jarvis" / "assets" / "jarvis.ico"
CLSID_SHELL_LINK = "00021401-0000-0000-c000-000000000046"
IID_SHELL_LINK_W = "000214f9-0000-0000-c000-000000000046"
IID_PERSIST_FILE = "0000010b-0000-0000-c000-000000000046"
IID_PROPERTY_STORE = "886d8eeb-8cf2-4446-8d02-cdba1dbdcf99"
PKEY_APP_USER_MODEL_ID = ("9f4c2855-9f79-4b39-a8d0-e1d42de1d5f3", 5)
# Must match jarvis.qt_app.APP_USER_MODEL_ID so a pinned shortcut and the open window share one taskbar button.
APP_USER_MODEL_ID = "Jarvis.Desktop"
VT_LPWSTR = 31


class PropertyKey(ct.Structure):
    _fields_ = [("fmtid", ct.c_ubyte * 16), ("pid", win.DWORD)]


class PropVariant(ct.Structure):
    _fields_ = [("vt", ct.c_ushort), ("reserved", ct.c_ushort * 3), ("value", ct.c_wchar_p), ("pad", ct.c_void_p)]


def guid(value):
    return (ct.c_ubyte * 16).from_buffer_copy(uuid.UUID(value).bytes_le)


def checked(result):
    if result < 0:
        raise OSError(f"Windows shortcut operation failed (HRESULT 0x{result & 0xffffffff:08x}).")


def com_call(pointer, index, result, parameter_types, *arguments):
    vtable = ct.cast(pointer, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
    method = ct.WINFUNCTYPE(result, ct.c_void_p, *parameter_types)(vtable[index])
    return method(pointer, *arguments)


def set_string(pointer, method, value):
    checked(com_call(pointer, method, win.LONG, (win.LPCWSTR,), str(value)))


def set_app_id(link):
    store = ct.c_void_p()
    checked(com_call(link, 0, win.LONG, (ct.c_void_p, ct.c_void_p),
                     ct.byref(guid(IID_PROPERTY_STORE)), ct.byref(store)))
    try:
        key = PropertyKey(guid(PKEY_APP_USER_MODEL_ID[0]), PKEY_APP_USER_MODEL_ID[1])
        value = PropVariant(VT_LPWSTR, (0, 0, 0), APP_USER_MODEL_ID, None)
        checked(com_call(store, 6, win.LONG, (ct.c_void_p, ct.c_void_p), ct.byref(key), ct.byref(value)))  # SetValue
        checked(com_call(store, 7, win.LONG, ()))  # Commit
    finally:
        com_call(store, 2, win.ULONG, ())


def shortcut(path, pythonw):
    dll = ct.windll.ole32
    link, persist = ct.c_void_p(), ct.c_void_p()
    checked(dll.CoInitializeEx(None, 2))
    try:
        checked(dll.CoCreateInstance(ct.byref(guid(CLSID_SHELL_LINK)), None, 1,
                                     ct.byref(guid(IID_SHELL_LINK_W)), ct.byref(link)))
        set_string(link, 20, pythonw)  # IShellLinkW.SetPath
        set_string(link, 11, subprocess.list2cmdline([str(ROOT / "Jarvis.pyw")]))
        set_string(link, 9, ROOT)
        set_string(link, 7, "Jarvis local desktop assistant")
        if ICON.is_file():
            checked(com_call(link, 17, win.LONG, (win.LPCWSTR, ct.c_int), str(ICON), 0))  # IShellLinkW.SetIconLocation
        set_app_id(link)
        checked(com_call(link, 0, win.LONG, (ct.c_void_p, ct.c_void_p),
                         ct.byref(guid(IID_PERSIST_FILE)), ct.byref(persist)))
        checked(com_call(persist, 6, win.LONG, (win.LPCWSTR, win.BOOL), str(path), True))
    finally:
        for pointer in (persist, link):
            if pointer:
                com_call(pointer, 2, win.ULONG, ())
        dll.CoUninitialize()


def folder(kind):
    path = ct.create_unicode_buffer(260)
    checked(ct.windll.shell32.SHGetFolderPathW(None, kind, None, 0, path))
    return Path(path.value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shortcut-directory", type=Path)
    parser.add_argument("--desktop-shortcut", action="store_true")
    parser.add_argument("--voice", action="store_true")
    parser.add_argument("--skip-dependencies", action="store_true")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 11):
        parser.error("Run this installer with py -3.11 on Windows.")
    env = ROOT / ".venv"
    python = env / "Scripts" / "python.exe"
    pythonw = env / "Scripts" / "pythonw.exe"
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(env)], cwd=ROOT, check=True)
    if not args.skip_dependencies:
        requirements = ["requirements.txt"]
        if args.voice:
            requirements.append("requirements-voice.txt")
        for name in requirements:
            subprocess.run([str(python), "-m", "pip", "install", "-r", name], cwd=ROOT, check=True)
    subprocess.run([str(python), "-c",
                    "import sys, jarvis.qt_app, jarvis.qml_app; assert sys.version_info[:2] == (3, 11)"],
                   cwd=ROOT, check=True)
    destinations = [args.shortcut_directory or folder(2)]  # Start menu, Programs
    if args.desktop_shortcut:
        destinations.append(folder(16))
    for directory in destinations:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory.resolve() / "Jarvis.lnk"
        shortcut(target, pythonw)
        print(target)


if __name__ == "__main__":
    main()
