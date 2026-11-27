"""Still images for the documentation and slides.

Every scene of the video can be rendered as a final-state still (architecture map,
execution flow, one card per walkthrough step, stats…), plus a file-level dependency
graph that has no video equivalent. Same renderer, so docs, slides and video match.
"""
from __future__ import annotations

import posixpath
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from ..analyzer import is_aux
from ..analyzer.model import Project
from ..content import Narrative
from . import theme
from .video import Fonts, Renderer, TimedScene, fit

STILL_NAMES = {"intro": "hero", "problem": "overview", "architecture": "architecture", "flow": "flow",
               "features": "features", "stats": "stats", "quickstart": "quickstart"}


def build_images(project: Project, n: Narrative, out_dir: Path, width: int = 1600, height: int = 900) -> dict[str, str]:
    """Render PNGs into ``out_dir`` and return {key: filename}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    r = Renderer(project, n, width, height, captions=False)
    made: dict[str, str] = {}
    for sc in n.scenes:
        if sc.id.startswith("tour"):
            key = f"tour-{sc.id[4:]}"
        elif sc.id in STILL_NAMES:
            key = STILL_NAMES[sc.id]
        else:
            continue
        ts = TimedScene(sc, 0.0, 8.0)
        img = r.frame(ts, 7.9, 1.0, 10.0, still=True)
        name = f"{key}.png"
        img.save(out_dir / name, optimize=True)
        made[key] = name
    graph = dependency_graph(project, out_dir / "dependency-graph.png")
    if graph:
        made["dependency-graph"] = graph.name
    return made


def dependency_graph(project: Project, path: Path, max_nodes: int = 14, width: int = 1600) -> Path | None:
    """Layered drawing of how the most important files import each other."""
    files = [f for f in project.ranked_files() if not is_aux(f.path)][:max_nodes]
    names = {f.path for f in files}
    edges = [(a, b) for a, b in project.module_graph if a in names and b in names and a != b]
    if len(files) < 2 or not edges:
        return None
    # layer = longest path from a node with no importers (bounded so cycles terminate)
    importers: dict[str, set[str]] = defaultdict(set)
    for a, b in edges:
        importers[b].add(a)
    layer = {f.path: 0 for f in files}
    for _ in range(len(files)):
        changed = False
        for a, b in edges:
            if layer[b] < layer[a] + 1 and layer[a] + 1 < 6:
                layer[b] = layer[a] + 1
                changed = True
        if not changed:
            break
    cols: dict[int, list[str]] = defaultdict(list)
    for f in files:
        cols[layer[f.path]].append(f.path)
    ncols = max(cols) + 1
    rows = max(len(v) for v in cols.values())
    box_w, box_h, gap_x, gap_y, pad = 250, 64, 70, 26, 60
    W = max(width, pad * 2 + ncols * box_w + (ncols - 1) * gap_x)
    H = pad * 2 + 70 + rows * box_h + (rows - 1) * gap_y
    img = Image.new("RGB", (W, H), theme.hex_to_rgb(theme.BG))
    d = ImageDraw.Draw(img)
    fonts = Fonts(1.0)
    d.text((pad, pad - 10), "Module dependency graph", font=fonts.get("bold", 30), fill=theme.hex_to_rgb(theme.TEXT))
    d.text((pad, pad + 30), "arrows point from a file to the files it imports", font=fonts.get("sans", 16),
           fill=theme.hex_to_rgb(theme.MUTED))
    total_w = ncols * box_w + (ncols - 1) * gap_x
    x_off = (W - total_w) / 2
    pos: dict[str, tuple[float, float]] = {}
    for c in range(ncols):
        col = cols.get(c, [])
        col_h = len(col) * box_h + (len(col) - 1) * gap_y
        y_off = pad + 70 + (rows * box_h + (rows - 1) * gap_y - col_h) / 2
        for i, p in enumerate(col):
            pos[p] = (x_off + c * (box_w + gap_x), y_off + i * (box_h + gap_y))
    muted = theme.hex_to_rgb("#4B5578")
    for a, b in edges:
        ax, ay = pos[a]
        bx, by = pos[b]
        if bx > ax:
            p1, p2 = (ax + box_w, ay + box_h / 2), (bx, by + box_h / 2)
        else:  # back edge: route below
            p1, p2 = (ax + box_w / 2, ay + box_h), (bx + box_w / 2, by + box_h)
        d.line((p1, p2), fill=muted, width=2)
        d.ellipse((p2[0] - 5, p2[1] - 5, p2[0] + 5, p2[1] + 5), fill=theme.hex_to_rgb(theme.ACCENT_2))
    for i, f in enumerate(files):
        x, y = pos[f.path]
        col = theme.hex_to_rgb(theme.PALETTE[layer[f.path] % len(theme.PALETTE)])
        d.rounded_rectangle((x, y, x + box_w, y + box_h), radius=12, fill=theme.hex_to_rgb(theme.SURFACE),
                            outline=col, width=2)
        d.text((x + 14, y + 10), fit(d, posixpath.basename(f.path), fonts.get("bold", 18), box_w - 28),
               font=fonts.get("bold", 18), fill=theme.hex_to_rgb(theme.TEXT))
        d.text((x + 14, y + 38), fit(d, f"{posixpath.dirname(f.path) or '.'} · {f.code_lines} loc", fonts.get("mono", 13),
                                     box_w - 28), font=fonts.get("mono", 13), fill=theme.hex_to_rgb(theme.MUTED))
    img.save(path, optimize=True)
    return path
