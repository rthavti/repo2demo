"""Shared visual identity for slides, docs site and video."""
from __future__ import annotations

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

BG = "#0B1020"
BG_2 = "#121a33"
SURFACE = "#182241"
TEXT = "#E8ECF8"
MUTED = "#98A2C3"
ACCENT = "#6EE7B7"   # mint
ACCENT_2 = "#818CF8"  # indigo
ACCENT_3 = "#F472B6"  # pink
WARN = "#FBBF24"
PALETTE = [ACCENT, ACCENT_2, ACCENT_3, WARN, "#38BDF8", "#A3E635", "#FB923C", "#C084FC"]

LANG_COLORS = {
    "Python": "#3572A5", "JavaScript": "#F1E05A", "TypeScript": "#3178C6", "Go": "#00ADD8",
    "Rust": "#DEA584", "Java": "#B07219", "Kotlin": "#A97BFF", "C#": "#178600", "C": "#555555",
    "C++": "#F34B7D", "Ruby": "#701516", "PHP": "#4F5D95", "Swift": "#F05138", "Shell": "#89E051",
    "HTML": "#E34C26", "CSS": "#563D7C", "SCSS": "#C6538C", "Vue": "#41B883", "Svelte": "#FF3E00",
    "Dart": "#00B4AB", "Scala": "#C22D40", "Elixir": "#6E4A7E", "Lua": "#000080", "SQL": "#E38C00",
    "Robot Framework": "#00C0B5", "Docker": "#384D54", "Terraform": "#7B42BC",
}


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def lang_color(lang: str, i: int = 0) -> str:
    return LANG_COLORS.get(lang, PALETTE[i % len(PALETTE)])


_FONT_CANDIDATES = {
    "sans": ["Inter-Regular.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "segoeui.ttf", "arial.ttf",
             "Arial.ttf", "Helvetica.ttc", "NotoSans-Regular.ttf"],
    "bold": ["Inter-Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "segoeuib.ttf", "arialbd.ttf",
             "Arial Bold.ttf", "Helvetica.ttc", "NotoSans-Bold.ttf"],
    "mono": ["JetBrainsMono-Regular.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "consola.ttf",
             "Consolas.ttf", "Menlo.ttc", "cour.ttf"],
}
_FONT_DIRS = [os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts"),
              str(Path.home() / "AppData/Local/Microsoft/Windows/Fonts"),
              "/usr/share/fonts", "/usr/local/share/fonts", str(Path.home() / ".fonts"),
              "/Library/Fonts", "/System/Library/Fonts", str(Path.home() / "Library/Fonts")]
_FC_NAMES = {"sans": "DejaVu Sans", "bold": "DejaVu Sans:bold", "mono": "DejaVu Sans Mono"}


@lru_cache(maxsize=None)
def font_path(kind: str) -> str | None:
    names = _FONT_CANDIDATES[kind]
    for d in _FONT_DIRS:
        base = Path(d)
        if not base.is_dir():
            continue
        for n in names:
            direct = base / n  # fast path (Windows keeps fonts flat)
            if direct.is_file():
                return str(direct)
        for n in names:
            try:
                hits = next(base.rglob(n), None)
            except OSError:
                hits = None
            if hits:
                return str(hits)
    if shutil.which("fc-match"):
        try:
            r = subprocess.run(["fc-match", "-f", "%{file}", _FC_NAMES[kind]], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5)
            if r.returncode == 0 and r.stdout and Path(r.stdout).exists():
                return r.stdout
        except (OSError, subprocess.SubprocessError):
            pass
    return None
