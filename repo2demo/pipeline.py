"""End-to-end orchestration: source → analysis → narrative → docs / slides / video → bundle."""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
import traceback
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from jinja2 import Environment, select_autoescape

from . import __version__
from .analyzer import analyze
from .content import build_narrative
from .generators import theme
from .ingest import resolve_source
from .llm import make_llm

log = logging.getLogger(__name__)
ALL_OUTPUTS = ("docs", "slides", "video")


def default_cache_dir() -> Path:
    base = os.environ.get("REPO2DEMO_CACHE") or os.path.join(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")), "repo2demo")
    return Path(base)


@dataclass
class Options:
    outputs: tuple[str, ...] = ALL_OUTPUTS
    provider: str = "auto"
    model: str | None = None
    duration: float = 60.0
    width: int = 1280
    height: int = 720
    fps: int = 24
    tts: str = "auto"
    voice: str = ""
    music: bool = True
    captions: bool = True
    ref: str | None = None
    max_files: int = 60
    refresh: bool = False
    zip: bool = True
    api_key: str | None = field(default=None, repr=False)  # never written to disk
    cache_dir: Path = field(default_factory=default_cache_dir)


@dataclass
class Report:
    source: str
    out_dir: str
    project: str = ""
    generated_by: str = ""
    outputs: dict[str, dict] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    version: str = __version__

    @property
    def ok(self) -> bool:
        return not self.errors


def run(source: str, out_dir: str | Path, opts: Options | None = None,
        progress: Callable[[str], None] | None = None) -> Report:
    opts = opts or Options()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda m: log.info(m))
    report = Report(source=source, out_dir=str(out))

    def step(name: str):
        class _Step:
            def __enter__(self_inner):
                self_inner.t = time.time()
                return self_inner

            def __exit__(self_inner, et, ev, tb):
                report.timings[name] = round(time.time() - self_inner.t, 2)
                if et is not None and et not in (KeyboardInterrupt, SystemExit):
                    report.errors[name] = f"{et.__name__}: {ev}"
                    say(f"[error] {name} failed: {ev}")
                    log.debug("".join(traceback.format_exception(et, ev, tb)))
                    return name not in {"ingest", "analyze"}  # fatal steps re-raise
                return False
        return _Step()

    say(f"Resolving source {source}")
    with step("ingest"):
        src = resolve_source(source, opts.cache_dir / "repos", ref=opts.ref, refresh=opts.refresh)
    say(f"Analyzing {src.root}")
    with step("analyze"):
        project = analyze(src.root, source=src.label)
        if not project.source_files():
            raise RuntimeError("no source files found to analyze")
    report.project = project.name
    (out / "analysis.json").write_text(json.dumps(project.to_dict(), indent=2, default=str), encoding="utf-8")
    say(f"Found {len(project.source_files())} source files, {project.total_lines:,} LOC, "
        f"{project.symbol_count:,} symbols ({', '.join(list(project.languages)[:3])})")

    with step("understand"):
        llm = make_llm(opts.provider, opts.model, cache_dir=opts.cache_dir / "llm", api_key=opts.api_key)
        say(f"Understanding the code with {llm.label if llm else 'heuristic analysis (no LLM configured)'}")
        narrative = build_narrative(project, llm, opts.duration, opts.max_files, say)
    if "understand" in report.errors:
        from .content import heuristic_narrative
        narrative = heuristic_narrative(project, opts.duration)
    report.generated_by = narrative.generated_by
    report.warnings.extend(narrative.warnings)
    (out / "narrative.json").write_text(json.dumps(narrative.to_dict(), indent=2, default=str), encoding="utf-8")

    images: dict[str, str] = {}
    if {"docs", "slides"} & set(opts.outputs):
        say("Rendering diagrams and code images")
        with step("images"):
            from .generators.images import build_images
            images = build_images(project, narrative, out / "images")
            report.outputs["images"] = {k: f"images/{v}" for k, v in images.items()}
    if "docs" in opts.outputs:
        say("Writing documentation")
        with step("docs"):
            from .generators.docs import build_docs
            report.outputs["docs"] = build_docs(project, narrative, out / "docs", out / "images", images)
    if "slides" in opts.outputs:
        say("Building slide deck")
        with step("slides"):
            from .generators.slides import build_slides
            report.outputs["slides"] = build_slides(project, narrative, out / "slides", out / "images", images)
    if "video" in opts.outputs:
        say("Producing demo video")
        with step("video"):
            from .generators.video import build_video
            report.outputs["video"] = build_video(
                project, narrative, out / "video", duration=opts.duration, width=opts.width, height=opts.height,
                fps=opts.fps, tts_engine=opts.tts, voice=opts.voice, music=opts.music, captions=opts.captions,
                progress=say)

    write_index(report, narrative, out)
    (out / "report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    if opts.zip:
        with step("bundle"):
            zpath = out.parent / f"{out.name}.zip"
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
                for f in sorted(out.rglob("*")):
                    if f.is_file():
                        z.write(f, f.relative_to(out))
            report.outputs["bundle"] = {"zip": str(zpath)}
            (out / "report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    say("Done" + (" with errors: " + ", ".join(report.errors) if report.errors else ""))
    return report


INDEX_TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{{ n.name }} — repo2demo</title>
<style>
body{margin:0;background:{{ t.BG }};color:{{ t.TEXT }};font:16px/1.6 Inter,system-ui,sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:48px 24px}h1{font-size:44px;margin:0}.tag{color:{{ t.ACCENT }};font-size:20px;margin:6px 0 28px}
video{width:100%;border-radius:16px;background:#000;box-shadow:0 20px 60px #0008}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;margin-top:28px}
.card{background:{{ t.SURFACE }};border-radius:14px;padding:20px}.card h3{margin:0 0 10px}.card a{display:block;color:{{ t.ACCENT_2 }};margin:4px 0}
.muted{color:{{ t.MUTED }};font-size:14px}.err{color:#f87171}
</style></head><body><div class="wrap">
<h1>{{ n.name }}</h1><div class="tag">{{ n.tagline }}</div>
{% if r.outputs.video %}<video controls poster="{{ r.outputs.video.poster }}" src="{{ r.outputs.video.mp4 }}">
<track kind="captions" src="{{ r.outputs.video.srt }}" srclang="en" label="English"></video>{% endif %}
<p>{{ n.summary }}</p>
<div class="grid">
{% if r.outputs.docs %}<div class="card"><h3>Documentation</h3><a href="{{ r.outputs.docs.site }}">Open docs site</a>
<a href="{{ r.outputs.docs.markdown }}">DOCUMENTATION.md</a>{% if r.outputs.docs.docx %}<a href="{{ r.outputs.docs.docx }}">Word (.docx)</a>{% endif %}<a href="docs/mkdocs.yml">mkdocs.yml</a></div>{% endif %}
{% if r.outputs.slides %}<div class="card"><h3>Slides</h3><a href="{{ r.outputs.slides.html }}">Present (reveal.js)</a>
<a href="{{ r.outputs.slides.pptx }}">PowerPoint (.pptx)</a><a href="{{ r.outputs.slides.marp }}">Marp markdown</a></div>{% endif %}
{% if r.outputs.video %}<div class="card"><h3>Video</h3><a href="{{ r.outputs.video.mp4 }}">demo.mp4 ({{ r.outputs.video.duration }}s)</a>
<a href="{{ r.outputs.video.srt }}">Captions (.srt)</a><span class="muted">Voice: {{ r.outputs.video.tts }}</span></div>{% endif %}
<div class="card"><h3>Data</h3><a href="analysis.json">analysis.json</a><a href="narrative.json">narrative.json</a><a href="report.json">report.json</a></div>
</div>
{% for k, v in r.errors.items() %}<p class="err">{{ k }} failed: {{ v }}</p>{% endfor %}
<p class="muted">Source: {{ r.source }} · content by {{ n.generated_by }} · repo2demo {{ r.version }}</p>
</div></body></html>"""


def write_index(report: Report, narrative, out: Path) -> None:
    env = Environment(autoescape=select_autoescape(["html"]))
    (out / "index.html").write_text(env.from_string(INDEX_TEMPLATE).render(r=report, n=narrative, t=theme), encoding="utf-8")


def clean_cache(opts: Options) -> None:
    shutil.rmtree(opts.cache_dir, ignore_errors=True)
