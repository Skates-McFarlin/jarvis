"""Shared desktop palette, typography, and keyboard focus treatment."""

import tkinter as tk
from tkinter import font, ttk


BG = "#f2f6fa"
SURFACE = "#ffffff"
INK = "#14273b"
MUTED = "#465c72"
LINE = "#c5d2df"
ACCENT = "#12555d"
FOCUS = "#1764a5"
SOFT = "#dcece9"
ERROR = "#8b3032"


def install(root):
    family = "Segoe UI"
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkCaptionFont"):
        font.nametofont(name, root).configure(family=family, size=11)
    root.configure(background=BG)
    for widget in ("Text", "Listbox"):
        for key, value in {
            "background": SURFACE, "foreground": INK, "insertBackground": INK,
            "selectBackground": ACCENT, "selectForeground": SURFACE,
            "highlightThickness": 2, "highlightBackground": LINE, "highlightColor": FOCUS,
            "borderWidth": 0, "relief": "flat",
        }.items():
            root.option_add(f"*{widget}.{key}", value)
    root.option_add("*Toplevel.background", BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=BG, foreground=INK, font=(family, 11),
                    bordercolor=LINE, focuscolor=FOCUS, troughcolor=BG, arrowsize=14)
    style.configure("Card.TFrame", background=SURFACE)
    style.configure("Card.TLabel", background=SURFACE)
    style.configure("Title.TLabel", font=(family, 22, "bold"))
    style.configure("Heading.TLabel", font=(family, 13, "bold"))
    style.configure("Meta.TLabel", foreground=MUTED, font=(family, 10))
    style.configure("Error.TLabel", foreground=ERROR)
    style.configure("TButton", background=SURFACE, padding=(10, 6), anchor="center")
    style.map("TButton", background=[("disabled", BG), ("pressed", SOFT), ("active", "#e6eef7")],
              foreground=[("disabled", "#596b7c")], bordercolor=[("focus", FOCUS)])
    style.configure("Primary.TButton", background=ACCENT, foreground=SURFACE, focuscolor=SURFACE)
    style.map("Primary.TButton", background=[("disabled", SOFT), ("pressed", "#10383d"), ("active", "#194b56")],
              foreground=[("disabled", MUTED), ("!disabled", SURFACE)])
    style.configure("Stop.TButton", foreground=ERROR)
    style.map("Stop.TButton", foreground=[("disabled", MUTED), ("!disabled", ERROR)])
    for name in ("TEntry", "TCombobox"):
        style.configure(name, padding=(6, 5), fieldbackground=SURFACE, selectbackground=ACCENT,
                        selectforeground=SURFACE)
        style.map(name, fieldbackground=[("readonly", SURFACE)], bordercolor=[("focus", FOCUS)])
    style.configure("TCheckbutton", indicatorcolor=SURFACE, padding=(2, 4))
    style.map("TCheckbutton", indicatorcolor=[("selected", ACCENT)], foreground=[("disabled", MUTED)])
    root.option_add("*TCombobox*Listbox.font", (family, 11))


def text_area(parent, **kwargs):
    return tk.Text(parent, font=("Segoe UI", 11), padx=12, pady=8, undo=False,
                   wrap="word", **kwargs)


def fit_window(window, width, height):
    """Size in Tk pixels, leaving room for the Windows taskbar at high scaling."""
    scale = float(window.tk.call("tk", "scaling")) / (96 / 72)
    w = min(round(width * scale), window.winfo_screenwidth() - 44)
    h = min(round(height * scale), window.winfo_screenheight() - 96)
    window.geometry(f"{w}x{h}")
