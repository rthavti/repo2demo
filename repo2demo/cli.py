"""Command line interface: ``repo2demo generate | analyze | serve | doctor``."""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sys
from pathlib import Path

from . import __version__


def _resolution(v: str) -> tuple[int, int]:
    presets = {"720p": (1280, 720), "1080p": (1920, 1080), "480p": (854, 480), "360p": (640, 360)}
    if v in presets:
        return presets[v]
    m = re.fullmatch(r"(\d+)x(\d+)", v)
    if not m:
        raise argparse.ArgumentTypeError("use WIDTHxHEIGHT or 360p/480p/720p/1080p")
    w, h = int(m.group(1)), int(m.group(2))
    return w - w % 2, h - h % 2


def _default_out(source: str) -> str:
    name = re.sub(r"\.git$", "", source.rstrip("/").split("/")[-1]) or "project"
    return str(Path("repo2demo-output") / re.sub(r"[^\w.-]+", "_", name))


def cmd_generate(a: argparse.Namespace) -> int:
    from .pipeline import ALL_OUTPUTS, Options, run

    outputs = tuple(o for o in ALL_OUTPUTS if o in (a.only or ALL_OUTPUTS) and o not in (a.skip or []))
    w, h = a.resolution
    opts = Options(outputs=outputs, provider=a.provider, model=a.model, duration=a.duration, width=w, height=h,
                   fps=a.fps, tts=a.tts, voice=a.voice, music=not a.no_music, captions=not a.no_captions,
                   ref=a.ref, max_files=a.max_files, refresh=a.refresh, zip=not a.no_zip)
    out = a.output or _default_out(a.source)
    report = run(a.source, out, opts, progress=lambda m: print(f"• {m}", flush=True))
    print()
    print(f"Output:      {report.out_dir}/index.html")
    for kind, files in report.outputs.items():
        for k, v in files.items():
            if k not in {"duration", "tts"}:
                print(f"  {kind:<7} {k:<9} {v}")
    for w_ in report.warnings:
        print(f"warning: {w_}")
    for k, v in report.errors.items():
        print(f"error:   {k}: {v}", file=sys.stderr)
    return 0 if report.ok else 1


def cmd_analyze(a: argparse.Namespace) -> int:
    from .analyzer import analyze
    from .ingest import resolve_source
    from .pipeline import default_cache_dir

    src = resolve_source(a.source, default_cache_dir() / "repos", ref=a.ref)
    p = analyze(src.root, source=src.label)
    if a.json:
        d = p.to_dict()
        if not a.full:
            d.pop("files")
            d["top_files"] = [{"path": f.path, "loc": f.code_lines, "score": f.score, "symbols": len(f.symbols)}
                              for f in p.ranked_files()[:20]]
        print(json.dumps(d, indent=2, default=str))
        return 0
    print(f"{p.name}  ({p.source})")
    print(f"  {len(p.source_files())} source files · {p.total_lines:,} LOC · {p.symbol_count:,} symbols")
    print("  languages:  " + ", ".join(f"{k} {v:,}" for k, v in list(p.languages.items())[:6]))
    if p.frameworks:
        print("  frameworks: " + ", ".join(p.frameworks))
    if p.entry_points:
        print("  entry:      " + ", ".join(p.entry_points[:4]))
    print("  key files:")
    for f in p.ranked_files()[:10]:
        print(f"    {f.score:6.2f}  {f.path}  ({f.code_lines} loc, {len(f.symbols)} symbols)")
    return 0


def cmd_serve(a: argparse.Namespace) -> int:
    from .web.app import create_app

    app = create_app(Path(a.workdir))
    print(f"repo2demo UI on http://{a.host}:{a.port}")
    app.run(host=a.host, port=a.port, threaded=True)
    return 0


def cmd_doctor(_: argparse.Namespace) -> int:
    from .generators import theme, tts
    from .llm import _ollama_up

    checks = [
        ("git", bool(shutil.which("git")), "needed for GitHub sources"),
        ("ffmpeg", bool(shutil.which("ffmpeg")), "needed for video"),
        ("TTS engines", bool(tts.available_engines()), ", ".join(tts.available_engines()) or "none → silent video"),
        ("pandoc", bool(shutil.which("pandoc")), "optional, enables .docx docs"),
        ("fonts", bool(theme.font_path("sans")), theme.font_path("sans") or "falls back to Pillow default"),
        ("ANTHROPIC_API_KEY", bool(os.environ.get("ANTHROPIC_API_KEY")), "Claude-written content"),
        ("Ollama", _ollama_up(), "local open-source LLM at $OLLAMA_HOST"),
    ]
    for name, ok, note in checks:
        print(f"  {'✔' if ok else '✘'} {name:<18} {note}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="repo2demo", description="Generate docs, slides and a demo video from any codebase.")
    p.add_argument("--version", action="version", version=f"repo2demo {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="analyze a repo and produce docs, slides and video")
    g.add_argument("source", help="local path, GitHub URL, or owner/repo")
    g.add_argument("-o", "--output", help="output directory (default: repo2demo-output/<name>)")
    g.add_argument("--ref", help="branch or tag to clone")
    g.add_argument("--only", nargs="+", choices=["docs", "slides", "video"])
    g.add_argument("--skip", nargs="+", choices=["docs", "slides", "video"])
    g.add_argument("--provider", default=os.environ.get("REPO2DEMO_PROVIDER", "auto"),
                   choices=["auto", "anthropic", "ollama", "none"], help="who writes the content (default: auto)")
    g.add_argument("--model", help="model name for the provider")
    g.add_argument("--max-files", type=int, default=60, help="files the LLM reads in depth (default 60)")
    g.add_argument("--duration", type=float, default=60, help="target video length in seconds (default 60)")
    g.add_argument("--resolution", type=_resolution, default=(1280, 720), help="720p (default), 1080p, or WxH")
    g.add_argument("--fps", type=int, default=24)
    g.add_argument("--tts", default="auto", choices=["auto", "piper", "espeak", "flite", "say", "none"])
    g.add_argument("--voice", default="", help="engine-specific voice (flite: slt/kal16/awb/rms; espeak: en-us…)")
    g.add_argument("--no-music", action="store_true", help="disable the generated ambient music bed")
    g.add_argument("--no-captions", action="store_true", help="do not burn captions into the video")
    g.add_argument("--no-zip", action="store_true", help="skip the zip bundle")
    g.add_argument("--refresh", action="store_true", help="re-clone remote repositories")
    g.set_defaults(fn=cmd_generate)

    an = sub.add_parser("analyze", help="print the static analysis of a repo")
    an.add_argument("source")
    an.add_argument("--ref")
    an.add_argument("--json", action="store_true")
    an.add_argument("--full", action="store_true", help="include every file in --json output")
    an.set_defaults(fn=cmd_analyze)

    s = sub.add_parser("serve", help="run the web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--workdir", default="repo2demo-output")
    s.set_defaults(fn=cmd_serve)

    d = sub.add_parser("doctor", help="check optional tools")
    d.set_defaults(fn=cmd_doctor)
    return p


def _utf8_console() -> None:
    """Windows consoles default to cp1252; never crash on → • ✔ in output."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    try:
        return args.fn(args)
    except KeyboardInterrupt:
        return 130
    except Exception as e:  # noqa: BLE001
        if args.verbose:
            raise
        print(f"error: {e}", file=sys.stderr)
        return 1
