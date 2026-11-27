"""Render a ~60 second narrated demo video with Pillow + ffmpeg (no proprietary tools).

Pipeline: narration per scene (TTS) → scene timings fitted to the target length →
frames drawn with Pillow and streamed to ffmpeg's stdin → audio (narration + a
procedurally generated ambient bed) muxed in → MP4 (H.264/AAC) + SRT captions + poster.
"""
from __future__ import annotations

import json
import logging
import math
import posixpath
import shutil
import subprocess
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pygments import lex
from pygments.lexers import TextLexer, get_lexer_by_name
from pygments.styles import get_style_by_name
from pygments.util import ClassNotFound

from ..analyzer.model import Project
from ..content import Narrative, Scene
from . import theme, tts

log = logging.getLogger(__name__)

MIN_SCENE = {"intro": 4.5, "problem": 6.0, "stats": 6.5, "architecture": 8.0, "features": 7.5,
             "code": 8.0, "quickstart": 5.5, "outro": 4.0}


# =============================================================================
# helpers
# =============================================================================
def ease_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


def ease_in_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def lerp_color(a: str | tuple, b: str | tuple, t: float) -> tuple[int, int, int]:
    ca = theme.hex_to_rgb(a) if isinstance(a, str) else a
    cb = theme.hex_to_rgb(b) if isinstance(b, str) else b
    t = max(0.0, min(1.0, t))
    return tuple(int(ca[i] + (cb[i] - ca[i]) * t) for i in range(3))  # type: ignore[return-value]


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


@dataclass
class TimedScene:
    scene: Scene
    start: float
    duration: float
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    audio_offset: float = 0.35


class Fonts:
    def __init__(self, scale: float):
        self.scale = scale
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def get(self, kind: str, size: int) -> ImageFont.FreeTypeFont:
        px = max(8, int(size * self.scale))
        key = (kind, px)
        if key not in self._cache:
            path = theme.font_path(kind)
            try:
                self._cache[key] = ImageFont.truetype(path, px) if path else ImageFont.load_default(px)
            except OSError:
                self._cache[key] = ImageFont.load_default(px)
        return self._cache[key]


def wrap(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=font) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def fit(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> str:
    """Truncate ``text`` with an ellipsis so it fits ``max_w`` pixels."""
    if draw.textlength(text, font=font) <= max_w:
        return text
    while text and draw.textlength(text + "…", font=font) > max_w:
        text = text[:-1]
    return text.rstrip() + "…"


# =============================================================================
# renderer
# =============================================================================
class Renderer:
    def __init__(self, project: Project, n: Narrative, width: int = 1280, height: int = 720, captions: bool = True):
        self.p, self.n = project, n
        self.W, self.H = width, height
        self.s = width / 1280
        self.f = Fonts(self.s)
        self.captions = captions
        self.bg = self._gradient()
        self.orbs = self._orbs()
        self.code_tokens = self._code_tokens()

    # ---- static assets ----------------------------------------------------
    def _gradient(self) -> np.ndarray:
        top, bot = np.array(theme.hex_to_rgb(theme.BG), float), np.array(theme.hex_to_rgb(theme.BG_2), float)
        y = np.linspace(0, 1, self.H)[:, None, None]
        x = np.linspace(0, 1, self.W)[None, :, None]
        g = top * (1 - y) + bot * y
        g = g + (x - 0.5) * 10  # subtle diagonal sheen
        return np.ascontiguousarray(np.clip(g, 0, 255).astype(np.uint8))

    def _orbs(self) -> list[tuple[Image.Image, Image.Image]]:
        orbs = []
        for color, r in ((theme.ACCENT_2, 260), (theme.ACCENT, 200), (theme.ACCENT_3, 170)):
            size = int(r * 2 * self.s)
            mask = Image.new("L", (size, size), 0)
            ImageDraw.Draw(mask).ellipse((size * .2, size * .2, size * .8, size * .8), fill=110)
            mask = mask.filter(ImageFilter.GaussianBlur(size * 0.12))
            orbs.append((Image.new("RGB", (size, size), theme.hex_to_rgb(color)), mask))
        return orbs

    def _code_tokens(self) -> list[list[tuple[str, tuple[int, int, int]]]]:
        h = self.n.highlight
        if not h:
            return []
        name = {"C#": "csharp", "C++": "cpp", "Shell": "bash", "Robot Framework": "robotframework"}.get(h.language, h.language.lower())
        try:
            lexer = get_lexer_by_name(name)
        except ClassNotFound:
            lexer = TextLexer()
        style = get_style_by_name("monokai")
        lines: list[list[tuple[str, tuple[int, int, int]]]] = [[]]
        for ttype, value in lex(h.code.expandtabs(4), lexer):
            st = style.style_for_token(ttype)
            col = theme.hex_to_rgb("#" + st["color"]) if st["color"] else (248, 248, 242)
            parts = value.split("\n")
            for j, part in enumerate(parts):
                if j:
                    lines.append([])
                if part:
                    lines[-1].append((part, col))
        while lines and not lines[-1]:
            lines.pop()
        return lines[:22]

    # ---- primitives --------------------------------------------------------
    def S(self, v: float) -> int:
        return int(v * self.s)

    def text(self, d, xy, s, size, color, a=1.0, kind="sans", anchor="la"):
        d.text((self.S(xy[0]), self.S(xy[1])), s, font=self.f.get(kind, size),
               fill=lerp_color(theme.BG, color, a), anchor=anchor)

    def header(self, d, title: str, t: float):
        a = ease_out(t / 0.5)
        dx = (1 - a) * -30
        d.rectangle((self.S(70 + dx), self.S(58), self.S(78 + dx), self.S(104)), fill=lerp_color(theme.BG, theme.ACCENT, a))
        self.text(d, (96 + dx, 54), title, 42, theme.TEXT, a, "bold")

    def panel(self, d, box, fill=theme.SURFACE, outline=None, a=1.0, radius=16, width=2):
        x0, y0, x1, y1 = (self.S(v) for v in box)
        d.rounded_rectangle((x0, y0, x1, y1), radius=self.S(radius), fill=lerp_color(theme.BG, fill, a),
                            outline=lerp_color(theme.BG, outline, a) if outline else None, width=self.S(width) or 1)

    # ---- frame -------------------------------------------------------------
    def frame(self, ts: TimedScene, t: float, global_t: float, total: float) -> Image.Image:
        img = Image.fromarray(self.bg.copy())
        sid = ts.scene.id
        if sid in {"intro", "outro"}:
            self._paste_orbs(img, global_t)
        d = ImageDraw.Draw(img)
        getattr(self, f"scene_{sid}")(d, img, ts.scene, t, ts.duration)
        # progress bar
        d.rectangle((0, 0, int(self.W * global_t / total), self.S(4)), fill=theme.hex_to_rgb(theme.ACCENT))
        if self.captions and sid not in {"intro", "outro"}:
            img = self._caption(img, ts, t)
        # fade in/out at scene boundaries
        fade = min(1.0, t / 0.35, (ts.duration - t) / 0.3)
        if fade < 1:
            arr = np.asarray(img).astype(np.float32)
            bg = self.bg.astype(np.float32)
            img = Image.fromarray((bg + (arr - bg) * max(0.0, fade)).astype(np.uint8))
        return img

    def _paste_orbs(self, img, gt):
        for i, (color, mask) in enumerate(self.orbs):
            cx = self.W * (0.25 + 0.5 * i / 2) + math.sin(gt * 0.35 + i * 2) * self.S(120)
            cy = self.H * (0.35 + 0.25 * (i % 2)) + math.cos(gt * 0.3 + i) * self.S(70)
            img.paste(color, (int(cx - color.width / 2), int(cy - color.height / 2)), mask)

    def _caption(self, img: Image.Image, ts: TimedScene, t: float) -> Image.Image:
        text = ts.scene.narration
        if not text:
            return img
        words = text.split()
        chunks, cur = [], []
        for w in words:
            cur.append(w)
            if len(cur) >= 11 or (w.endswith((".", "!", "?")) and len(cur) >= 5):
                chunks.append(" ".join(cur))
                cur = []
        if cur:
            chunks.append(" ".join(cur))
        speech = len(ts.audio) / tts.SAMPLE_RATE if len(ts.audio) else max(1.0, ts.duration - 0.8)
        rel = (t - ts.audio_offset) / max(0.5, speech)
        if rel < 0 or rel > 1.05:
            return img
        total_words = len(words)
        acc, idx = 0, 0
        for i, c in enumerate(chunks):
            acc += len(c.split())
            if rel * total_words <= acc:
                idx = i
                break
            idx = i
        line = chunks[idx]
        d = ImageDraw.Draw(img)
        font = self.f.get("sans", 24)
        tw = d.textlength(line, font=font)
        cx, y = self.W / 2, self.H - self.S(54)
        arr = np.asarray(img).copy()
        x0, x1 = int(max(0, cx - tw / 2 - self.S(18))), int(min(self.W, cx + tw / 2 + self.S(18)))
        y0, y1 = int(y - self.S(22)), int(y + self.S(22))
        arr[y0:y1, x0:x1] = (arr[y0:y1, x0:x1] * 0.35).astype(np.uint8)
        img = Image.fromarray(arr)
        ImageDraw.Draw(img).text((cx, y), line, font=font, fill=(240, 243, 250), anchor="mm")
        return img

    # ---- scenes -------------------------------------------------------------
    def scene_intro(self, d, img, sc: Scene, t, dur):
        a1, a2, a3 = ease_out((t - .2) / .8), ease_out((t - .9) / .8), ease_out((t - 1.6) / .8)
        name = self.n.name
        size = 96 if len(name) <= 14 else 76 if len(name) <= 22 else 58
        self.text(d, (640, 300 + (1 - a1) * 30), name, size, theme.TEXT, a1, "bold", "mm")
        w = 160 * a2
        d.rounded_rectangle((self.S(640 - w), self.S(362), self.S(640 + w), self.S(368)), radius=self.S(3),
                            fill=lerp_color(theme.BG, theme.ACCENT, a2))
        font = self.f.get("sans", 30)
        for i, line in enumerate(wrap(d, self.n.tagline, font, self.S(1000))[:2]):
            self.text(d, (640, 410 + i * 42 + (1 - a2) * 20), line, 30, theme.ACCENT, a2, "sans", "mm")
        meta = " · ".join(x for x in [self.p.primary_language, *self.p.runtime_frameworks()[:2]] if x)
        self.text(d, (640, 520), meta, 20, theme.MUTED, a3, "sans", "mm")

    def scene_problem(self, d, img, sc: Scene, t, dur):
        self.header(d, sc.title, t)
        example = next((u for u in self.n.usage if u.language.lower() not in
                        {"", "bash", "sh", "shell", "console", "zsh", "text"}), self.n.usage[0] if self.n.usage else None)
        font = self.f.get("sans", 32)
        body = self.n.problem if self.n.problem else self.n.summary
        max_lines = 3 if example else 7
        lines = wrap(d, body, font, self.S(1060))[:max_lines]
        for i, line in enumerate(lines):
            a = ease_out((t - 0.5 - i * 0.3) / 0.6)
            self.text(d, (100, 165 + i * 50 + (1 - a) * 18), line, 32, theme.TEXT, a)
        y = 190 + len(lines) * 50
        if self.n.audience:
            a = ease_out((t - 0.7 - len(lines) * 0.3) / 0.6)
            label = "For: " + self.n.audience
            tw = d.textlength(label, font=self.f.get("sans", 22)) / self.s
            self.panel(d, (100, y, min(1180, 100 + 44 + tw), y + 50), a=a, outline=theme.ACCENT_2)
            self.text(d, (122, y + 25), fit(d, label, self.f.get("sans", 22), self.S(1030)), 22, theme.ACCENT_2, a, "sans", "lm")
            y += 74
        if example:
            a = ease_out((t - 1.6) / 0.7)
            code_lines = example.code.expandtabs(2).splitlines()[: max(3, int((640 - y - 40) // 26))]
            self.panel(d, (100, y, 1180, min(640, y + 30 + len(code_lines) * 26)), fill="#0A0E1A", outline="#2A3358", a=a, radius=12)
            for i, line in enumerate(code_lines):
                self.text(d, (124, y + 16 + i * 26), fit(d, line, self.f.get("mono", 18), self.S(1030)), 18, "#C9D1F0", a, "mono")

    def scene_stats(self, d, img, sc: Scene, t, dur):
        self.header(d, sc.title, t)
        p = self.p
        tiles = [("Source files", len(p.source_files())), ("Lines of code", p.total_lines),
                 ("Symbols", p.symbol_count),
                 (("Recent contributors" if p.git.shallow else "Contributors"), p.git.contributors)
                 if p.git.contributors else ("Languages", len(p.languages))]
        tw, gap = 260, 26
        for i, (label, value) in enumerate(tiles):
            a = ease_out((t - 0.3 - i * 0.18) / 0.6)
            x = 100 + i * (tw + gap)
            y = 160 + (1 - a) * 30
            self.panel(d, (x, y, x + tw, y + 150), a=a)
            v = int(value * ease_in_out((t - 0.4) / 1.6))
            self.text(d, (x + tw / 2, y + 62), f"{v:,}", 50, theme.PALETTE[i], a, "bold", "mm")
            self.text(d, (x + tw / 2, y + 116), label, 20, theme.MUTED, a, "sans", "mm")
        total = sum(p.languages.values()) or 1
        langs = [(l, v) for l, v in p.languages.items() if v / total >= 0.01][:5]
        maxv = max([v for _, v in langs] or [1])
        for i, (lang, v) in enumerate(langs):
            y = 370 + i * 48
            a = ease_out((t - 1.0 - i * 0.15) / 0.5)
            self.text(d, (100, y + 14), lang, 22, theme.TEXT, a, "sans", "lm")
            g = ease_out((t - 1.2 - i * 0.15) / 1.0)
            w = 700 * v / maxv * g
            if w > 2:
                d.rounded_rectangle((self.S(330), self.S(y), self.S(330 + w), self.S(y + 28)), radius=self.S(6),
                                    fill=theme.hex_to_rgb(theme.lang_color(lang, i)))
            self.text(d, (345 + w, y + 14), f"{100 * v / total:.0f}%", 20, theme.MUTED, a * g, "sans", "lm")

    def _arch_layout(self):
        comps = self.n.components[:6]
        k = len(comps)
        cols = 3 if k > 4 else 2 if k > 1 else 1
        rows = max(1, math.ceil(k / cols))
        bw, bh, gx, gy = (330 if cols == 3 else 460), (150 if rows > 1 else 200), 50, 50
        total_w = cols * bw + (cols - 1) * gx
        x0 = (1280 - total_w) / 2
        y0 = 150 if rows > 1 else 220
        boxes = {}
        for i, c in enumerate(comps):
            r, col = divmod(i, cols)
            boxes[c.name] = (x0 + col * (bw + gx), y0 + r * (bh + gy), bw, bh)
        return comps, boxes

    def scene_architecture(self, d, img, sc: Scene, t, dur):
        self.header(d, sc.title, t)
        comps, boxes = self._arch_layout()
        step = min(0.6, (dur * 0.45) / max(1, len(comps)))
        # edges first (under boxes)
        edge_t = ease_out((t - 0.4 - len(comps) * step) / 1.0)
        if edge_t > 0:
            for c in comps:
                for dep in c.depends_on:
                    if dep in boxes and dep != c.name:
                        ax, ay, aw, ah = boxes[c.name]
                        bx, by, bw, bh = boxes[dep]
                        p1 = (ax + aw / 2, ay + ah / 2)
                        p2 = (bx + bw / 2, by + bh / 2)
                        end = (p1[0] + (p2[0] - p1[0]) * edge_t, p1[1] + (p2[1] - p1[1]) * edge_t)
                        d.line((self.S(p1[0]), self.S(p1[1]), self.S(end[0]), self.S(end[1])),
                               fill=lerp_color(theme.BG, theme.MUTED, 0.7), width=max(1, self.S(3)))
        for i, c in enumerate(comps):
            a = ease_out((t - 0.4 - i * step) / 0.5)
            if a <= 0:
                continue
            x, y, w, h = boxes[c.name]
            col = theme.PALETTE[i % len(theme.PALETTE)]
            grow = 0.9 + 0.1 * a
            cx, cy = x + w / 2, y + h / 2
            bx0, by0 = cx - w * grow / 2, cy - h * grow / 2
            self.panel(d, (bx0, by0, bx0 + w * grow, by0 + h * grow), outline=col, a=a, width=3)
            self.text(d, (bx0 + 22, by0 + 20), fit(d, c.name, self.f.get("bold", 26), self.S(w - 44)), 26, col, a, "bold")
            font = self.f.get("sans", 18)
            for j, line in enumerate(wrap(d, c.responsibility, font, self.S(w - 44))[:3 if h > 160 else 2]):
                self.text(d, (bx0 + 22, by0 + 64 + j * 26), line, 18, theme.MUTED, a)
            if c.lines:
                self.text(d, (bx0 + w * grow - 18, by0 + h * grow - 18), f"{c.lines:,} loc", 15, theme.MUTED, a * .8,
                          "mono", "rs")

    def scene_features(self, d, img, sc: Scene, t, dur):
        self.header(d, sc.title, t)
        feats = self.n.features[:6]
        cols = 2 if len(feats) > 3 else 1
        rows = max(1, math.ceil(len(feats) / cols))
        cw = 530 if cols == 2 else 1080
        ch = min(140, (520 - (rows - 1) * 22) / rows)
        step = min(0.7, dur * 0.5 / max(1, len(feats)))
        for i, f in enumerate(feats):
            a = ease_out((t - 0.4 - i * step) / 0.6)
            if a <= 0:
                continue
            r, c = divmod(i, cols)
            x = 100 + c * (cw + 20) + (1 - a) * 40
            y = 145 + r * (ch + 22)
            col = theme.PALETTE[i % len(theme.PALETTE)]
            self.panel(d, (x, y, x + cw, y + ch), a=a)
            d.rounded_rectangle((self.S(x), self.S(y), self.S(x + 8), self.S(y + ch)), radius=self.S(4),
                                fill=lerp_color(theme.BG, col, a))
            tfont = self.f.get("bold", 24)
            tlines = wrap(d, f.title, tfont, self.S(cw - 56))
            if not f.description and len(tlines) > 1:
                tlines = tlines[:2]
            else:
                tlines = [fit(d, tlines[0] if len(tlines) == 1 else f.title, tfont, self.S(cw - 56))]
            for j, tl in enumerate(tlines):
                self.text(d, (x + 30, y + 20 + j * 32), tl, 24, theme.TEXT, a, "bold")
            font = self.f.get("sans", 18)
            nlines = max(1, int((ch - 70) // 25))
            for j, line in enumerate(wrap(d, f.description, font, self.S(cw - 56))[:nlines]):
                self.text(d, (x + 30, y + 64 + j * 25), line, 18, theme.MUTED, a)

    def scene_code(self, d, img, sc: Scene, t, dur):
        h = self.n.highlight
        self.header(d, sc.title, t)
        if not h:
            return
        a = ease_out((t - 0.2) / 0.5)
        x0, y0, x1, y1 = 100, 140, 1180, 640
        self.panel(d, (x0, y0, x1, y1), fill="#0A0E1A", outline="#2A3358", a=a, radius=14)
        d.rounded_rectangle((self.S(x0), self.S(y0), self.S(x1), self.S(y0 + 44)), radius=self.S(14),
                            fill=lerp_color(theme.BG, "#141A2E", a))
        for i, col in enumerate(("#FF5F57", "#FEBC2E", "#28C840")):
            cx = x0 + 26 + i * 22
            d.ellipse((self.S(cx - 7), self.S(y0 + 15), self.S(cx + 7), self.S(y0 + 29)), fill=lerp_color(theme.BG, col, a))
        self.text(d, (x0 + 110, y0 + 22), f"{h.file}  ·  {h.symbol}", 17, theme.MUTED, a, "mono", "lm")
        lines = self.code_tokens
        n = len(lines) or 1
        size = 20 if n <= 14 else 17 if n <= 18 else 15
        lh = size * 1.45
        font = self.f.get("mono", size)
        total_chars = sum(len(tok) for line in lines for tok, _ in line) + n
        typed = int(total_chars * ease_in_out((t - 0.6) / max(1.0, dur * 0.55)))
        count = 0
        cursor = None
        max_w = self.S(x1 - x0 - 110)
        for li, line in enumerate(lines):
            y = y0 + 64 + li * lh
            if y > y1 - 20:
                break
            self.text(d, (x0 + 50, y), str(h.start + li), size, "#4B5578", a, "mono", "ra")
            x = self.S(x0 + 72)
            for tok, col in line:
                if count >= typed:
                    break
                visible = tok[: max(0, typed - count)]
                count += len(tok)
                if x - self.S(x0 + 72) + d.textlength(visible, font=font) > max_w:
                    visible = visible[: max(0, int(len(visible) * 0.6))]
                d.text((x, self.S(y)), visible, font=font, fill=col)
                x += int(d.textlength(visible, font=font))
                if count >= typed:
                    cursor = (x, self.S(y))
            count += 1
            if count >= typed and cursor is None:
                cursor = (x, self.S(y))
                break
        if cursor and int(t * 2.5) % 2 == 0:
            d.rectangle((cursor[0] + 2, cursor[1], cursor[0] + self.S(10), cursor[1] + self.S(size * 1.1)),
                        fill=theme.hex_to_rgb(theme.ACCENT))

    def scene_quickstart(self, d, img, sc: Scene, t, dur):
        self.header(d, sc.title, t)
        steps = self.n.getting_started[:5]
        a = ease_out((t - 0.2) / 0.5)
        x0, y0, x1, y1 = 140, 140, 1140, 620
        self.panel(d, (x0, y0, x1, y1), fill="#070A12", outline="#2A3358", a=a, radius=14)
        self.text(d, (x0 + 24, y0 + 22), "terminal", 16, theme.MUTED, a, "mono", "lm")
        cmds: list[tuple[str, bool]] = []
        for s in steps:
            cmds.append((f"# {s.title}", False))
            for c in (s.command or "").splitlines()[:3]:
                cmds.append((c[:78], True))
        cmds = cmds[:13]
        total = sum(len(c) for c, _ in cmds) + len(cmds)
        typed = int(total * ease_in_out((t - 0.4) / max(1.0, dur * 0.5)))
        count = 0
        for i, (c, is_cmd) in enumerate(cmds):
            if count >= typed:
                break
            vis = c[: typed - count]
            count += len(c) + 1
            y = y0 + 60 + i * 33
            if is_cmd:
                self.text(d, (x0 + 30, y), "$", 20, theme.ACCENT, a, "mono")
                self.text(d, (x0 + 56, y), vis, 20, "#F8F8F2", a, "mono")
            else:
                self.text(d, (x0 + 30, y), vis, 18, "#6B7499", a, "mono")

    def scene_outro(self, d, img, sc: Scene, t, dur):
        a1, a2 = ease_out((t - 0.2) / 0.7), ease_out((t - 0.8) / 0.7)
        self.text(d, (640, 290), self.n.name, 80 if len(self.n.name) < 18 else 60, theme.TEXT, a1, "bold", "mm")
        self.text(d, (640, 370), "Docs  ·  Slides  ·  Demo", 26, theme.ACCENT, a2, "sans", "mm")
        src = self.p.source if self.p.source.startswith("http") else ""
        if src:
            self.text(d, (640, 430), src.replace("https://", ""), 22, theme.MUTED, a2, "mono", "mm")
        self.text(d, (640, 640), "made with repo2demo", 16, theme.MUTED, a2 * 0.8, "sans", "mm")


# =============================================================================
# orchestration
# =============================================================================
def plan_timeline(n: Narrative, audio: dict[str, np.ndarray], target: float, has_tts: bool) -> list[TimedScene]:
    timed = []
    scale = max(0.4, min(2.0, target / 60))
    for sc in n.scenes:
        samples = audio.get(sc.id, np.zeros(0, dtype=np.float32))
        speech = len(samples) / tts.SAMPLE_RATE if len(samples) else len(sc.narration.split()) / 2.5
        dur = max(MIN_SCENE.get(sc.id, 5.0) * scale, speech + 0.9, 2.5)
        timed.append(TimedScene(sc, 0.0, dur, samples))
    total = sum(t.duration for t in timed)
    if total < target:  # stretch visual-heavy scenes to hit the target length
        extra = target - total
        weights = {"architecture": 3, "code": 3, "features": 2, "stats": 2, "quickstart": 1, "problem": 1}
        wsum = sum(weights.get(t.scene.id, 0) for t in timed) or 1
        for t in timed:
            t.duration += extra * weights.get(t.scene.id, 0) / wsum
    start = 0.0
    for t in timed:
        t.start = start
        start += t.duration
    return timed


def build_audio(timed: list[TimedScene], total: float, music: bool) -> np.ndarray:
    rate = tts.SAMPLE_RATE
    n = int(math.ceil(total * rate)) + rate
    voice = np.zeros(n, dtype=np.float32)
    for t in timed:
        if len(t.audio):
            s = int((t.start + t.audio_offset) * rate)
            seg = t.audio[: max(0, n - s)]
            peak = float(np.max(np.abs(seg))) if len(seg) else 0
            voice[s:s + len(seg)] += seg * (0.9 / peak if peak > 0 else 1)
    out = voice
    if music:
        bed = tts.ambient_music(n / rate)[:n]
        env = np.convolve((np.abs(voice) > 0.02).astype(np.float32), np.ones(rate // 4) / (rate // 4), "same")
        duck = 0.11 - 0.07 * np.clip(env * 3, 0, 1)
        out = voice + bed * duck
    return np.clip(out, -1, 1)


def write_srt(timed: list[TimedScene], path: Path) -> None:
    def ts(x: float) -> str:
        h, rem = divmod(x, 3600)
        m, s = divmod(rem, 60)
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s - int(s)) * 1000):03d}"

    out, i = [], 1
    for t in timed:
        if not t.scene.narration:
            continue
        speech = len(t.audio) / tts.SAMPLE_RATE if len(t.audio) else t.duration - 0.8
        words = t.scene.narration.split()
        chunks = [" ".join(words[k:k + 11]) for k in range(0, len(words), 11)]
        per = speech / max(1, len(chunks))
        for j, c in enumerate(chunks):
            a = t.start + t.audio_offset + j * per
            out.append(f"{i}\n{ts(a)} --> {ts(min(t.start + t.duration, a + per))}\n{textwrap.fill(c, 60)}\n")
            i += 1
    path.write_text("\n".join(out))


def build_video(project: Project, n: Narrative, out_dir: Path, duration: float = 60, width: int = 1280,
                height: int = 720, fps: int = 24, tts_engine: str = "auto", voice: str = "",
                music: bool = True, captions: bool = True,
                progress: Callable[[str], None] | None = None) -> dict[str, str]:
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg is required to render the video (apt install ffmpeg / brew install ffmpeg)")
    say = progress or (lambda m: None)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "_work"
    work.mkdir(exist_ok=True)
    engine = tts.pick_engine(tts_engine)
    say(f"Narrating {len(n.scenes)} scenes with TTS engine: {engine}")
    audio: dict[str, np.ndarray] = {}
    for sc in n.scenes:
        if engine != "none" and sc.narration:
            audio[sc.id] = tts.synthesize(sc.narration, work / f"{sc.id}.wav", engine, voice)
    timed = plan_timeline(n, audio, duration, engine != "none")
    total = sum(t.duration for t in timed)
    track = build_audio(timed, total, music)
    tts.write_wav(work / "track.wav", track)
    write_srt(timed, out_dir / "demo.srt")

    renderer = Renderer(project, n, width, height, captions)
    nframes = int(total * fps)
    mp4 = out_dir / "demo.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
           "-i", str(work / "track.wav"),
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           "-c:a", "aac", "-b:a", "160k", "-shortest", str(mp4)]
    say(f"Rendering {nframes} frames ({total:.1f}s at {width}x{height}, {fps} fps)")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    poster_at = next((t.start + t.duration * 0.7 for t in timed if t.scene.id == "architecture"), total * 0.4)
    poster_saved = False
    idx = 0
    try:
        for i in range(nframes):
            gt = i / fps
            while idx < len(timed) - 1 and gt >= timed[idx].start + timed[idx].duration:
                idx += 1
            ts = timed[idx]
            frame = renderer.frame(ts, gt - ts.start, gt, total)
            if not poster_saved and gt >= poster_at:
                frame.save(out_dir / "poster.png")
                poster_saved = True
            proc.stdin.write(frame.tobytes())  # type: ignore[union-attr]
            if i and i % (fps * 10) == 0:
                say(f"  rendered {i}/{nframes} frames")
    except BrokenPipeError:
        pass
    finally:
        if proc.stdin:
            proc.stdin.close()
        err = proc.stderr.read().decode(errors="ignore") if proc.stderr else ""
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {err[-800:]}")
    (out_dir / "timeline.json").write_text(json.dumps(
        [{"scene": t.scene.id, "start": round(t.start, 2), "duration": round(t.duration, 2),
          "narration": t.scene.narration} for t in timed], indent=2))
    shutil.rmtree(work, ignore_errors=True)
    say(f"Video ready: {total:.1f}s")
    return {"mp4": "video/demo.mp4", "srt": "video/demo.srt", "poster": "video/poster.png",
            "duration": f"{total:.1f}", "tts": engine}
