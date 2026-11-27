"""Documentation generator: Markdown pages, a static HTML site, mkdocs config and optional .docx."""
from __future__ import annotations

import html
import posixpath
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import markdown as md
from jinja2 import Environment, select_autoescape
from pygments.formatters import HtmlFormatter

from ..analyzer.model import Project
from ..content import Narrative
from . import theme

PAGES = [
    ("index", "Overview"),
    ("getting-started", "Getting Started"),
    ("architecture", "Architecture"),
    ("walkthrough", "Implementation Walkthrough"),
    ("api-reference", "API Reference"),
    ("dependencies", "Dependencies"),
    ("project-stats", "Project Stats"),
]


def _mermaid_id(name: str) -> str:
    return "n_" + re.sub(r"\W+", "_", name).strip("_")


def _mermaid_label(text: str) -> str:
    return text.replace('"', "'").replace("[", "(").replace("]", ")")


def components_mermaid(n: Narrative) -> str:
    lines = ["flowchart LR"]
    names = {c.name for c in n.components}
    for c in n.components:
        lines.append(f'    {_mermaid_id(c.name)}["{_mermaid_label(c.name)}"]')
    edges = 0
    for c in n.components:
        for d in c.depends_on:
            if d in names and d != c.name:
                lines.append(f"    {_mermaid_id(c.name)} --> {_mermaid_id(d)}")
                edges += 1
    if edges == 0 and len(n.components) > 1:  # show reading order when no import edges are known
        for a, b in zip(n.components, n.components[1:]):
            lines.append(f"    {_mermaid_id(a.name)} -.-> {_mermaid_id(b.name)}")
    return "\n".join(lines)


def source_link(project: Project, path: str, line: int | None = None) -> str | None:
    """Link to a file on GitHub when the project came from (or has a remote on) GitHub."""
    remote = project.source if "github.com" in project.source else project.git.remote
    m = re.search(r"github\.com[:/]([^/\s]+)/([^/\s#?]+?)(?:\.git)?(?:/tree/([^/\s]+)(?:/(\S+))?)?/?$", remote or "")
    if not m:
        return None
    owner, repo = m.group(1), m.group(2)
    ref = m.group(3) or project.git.branch or "main"
    if ref == "HEAD":
        ref = "main"
    prefix = (m.group(4).strip("/") + "/") if m.group(4) else ""
    return f"https://github.com/{owner}/{repo}/blob/{ref}/{prefix}{path}" + (f"#L{line}" if line else "")


def _code(code: str, lang: str = "") -> str:
    fence = "````" if "```" in code else "```"
    return f"{fence}{lang.lower() if lang else ''}\n{code}\n{fence}"


def _esc(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def _img(images: dict[str, str], key: str, alt: str) -> list[str]:
    return [f"![{alt}](images/{images[key]})", ""] if key in images else []


def build_markdown(project: Project, n: Narrative, images: dict[str, str] | None = None) -> dict[str, str]:
    pages: dict[str, str] = {}
    images = images or {}

    # ---------------------------------------------------------------- overview
    o = [f"# {n.name}", "", *_img(images, "hero", n.name), f"> {n.tagline}", "", n.summary, ""]
    if n.problem and n.problem != n.summary:
        o += ["## Why it exists", "", n.problem, ""]
    if n.audience:
        o += [f"**Who it is for:** {n.audience}", ""]
    if n.features:
        o += ["## Key features", ""]
        o += [f"- **{f.title}**" + (f" — {f.description}" if f.description else "") for f in n.features]
        o.append("")
        o += _img(images, "features", "Key features")
    if n.tour:
        o += ["## How it is implemented", "",
              "The [Implementation Walkthrough](walkthrough.md) follows the code path through "
              + ", ".join(f"`{t.symbol}`" for t in n.tour) + ".", ""]
    if n.tech_stack:
        o += ["## Tech stack", "", " · ".join(f"`{t}`" for t in n.tech_stack), ""]
    o += ["## At a glance", "", "| Metric | Value |", "|---|---|",
          f"| Primary language | {project.primary_language} |",
          f"| Source files | {len(project.source_files())} |",
          f"| Lines of code | {project.total_lines:,} |",
          f"| Symbols (classes, functions…) | {project.symbol_count:,} |",
          f"| Tests | {'yes' if project.has_tests else 'not found'} |",
          f"| CI | {', '.join(project.ci_systems) or 'not found'} |",
          f"| License | {project.license or 'not specified'} |", ""]
    o += ["## Documentation map", ""]
    o += [f"- [{title}]({slug}.md)" for slug, title in PAGES[1:]]
    pages["index"] = "\n".join(o)

    # --------------------------------------------------------- getting started
    g = ["# Getting Started", "", *_img(images, "quickstart", "Getting started")]
    if n.getting_started:
        for i, st in enumerate(n.getting_started, 1):
            g += [f"## {i}. {st.title}", ""]
            if st.command:
                g += [_code(st.command, "bash"), ""]
    else:
        g += ["No setup instructions could be derived from the repository.", ""]
    if n.usage:
        g += ["## Usage examples", ""]
        for u in n.usage:
            g += [f"### {u.title}", "", _code(u.code, u.language), ""]
    if project.scripts:
        g += ["## Available commands", "", "| Command | Runs |", "|---|---|"]
        g += [f"| `{_esc(k)}` | {('`' + _esc(v[:120]) + '`') if v else ''} |" for k, v in list(project.scripts.items())[:25]]
        g.append("")
    if project.entry_points:
        g += ["## Entry points", ""] + [f"- `{e}`" for e in project.entry_points] + [""]
    pages["getting-started"] = "\n".join(g)

    # ------------------------------------------------------------ architecture
    a = ["# Architecture", "", n.summary, "", "## Component map", ""]
    a += _img(images, "architecture", "Component map") or ["```mermaid", components_mermaid(n), "```", ""]
    for c in n.components:
        a += [f"### {c.name}", "", c.responsibility or "", ""]
        if c.lines:
            a.append(f"*{c.lines:,} lines of code*")
            a.append("")
        if c.files:
            a += [f"- `{p}`" + (f" — {n.file_summaries[p]}" if p in n.file_summaries else "") for p in c.files]
            a.append("")
        if c.depends_on:
            a += [f"Depends on: {', '.join(c.depends_on)}", ""]
    if n.data_flow:
        a += ["## How it works", "", *_img(images, "flow", "How it works")]
        a += [f"{i}. {s}" for i, s in enumerate(n.data_flow, 1)] + [""]
    if "dependency-graph" in images:
        a += ["## Module dependency graph", "", "How the most important files import each other.", "",
              *_img(images, "dependency-graph", "Module dependency graph")]
    if n.highlight and not n.tour:
        h = n.highlight
        link = source_link(project, h.file, h.start)
        a += ["## Code highlight", "", f"`{h.symbol}` in `{h.file}`" + (f" ([source]({link}))" if link else ""), "",
              h.explanation, "", _code(h.code, h.language), ""]
    pages["architecture"] = "\n".join(a)

    # ------------------------------------------------------ implementation walkthrough
    w = ["# Implementation Walkthrough", ""]
    if n.tour:
        w += ["This page follows the code path step by step, starting at an entry point and moving through the "
              "code it calls. Each step shows the real source, what it does, and where it hands off next.", ""]
        w += [" → ".join(f"**{i}. `{t.symbol}`**" for i, t in enumerate(n.tour, 1)), ""]
        for i, t in enumerate(n.tour, 1):
            link = source_link(project, t.file, t.start)
            w += [f"## Step {i}: `{t.symbol}`", "", *_img(images, f"tour-{i}", f"Step {i}: {t.symbol}")]
            w += [f"**File:** `{t.file}` (lines {t.start}–{t.end})" + (f" · [view source]({link})" if link else ""), ""]
            if t.explanation:
                w += [t.explanation, ""]
            if t.context:
                w += [f"*Module context:* {t.context}", ""]
            w += [_code(t.code, t.language), ""]
            if t.focus:
                w += ["**Look closely at:** " + ", ".join(
                    f"line {t.start + a - 1}" if a == b else f"lines {t.start + a - 1}–{t.start + b - 1}" for a, b in t.focus), ""]
            if i < len(n.tour):
                nxt = n.tour[i]
                w += [("It then calls into" if nxt.linked else "Next stop:") + f" `{nxt.symbol}` in `{nxt.file}`.", ""]
    else:
        w += ["No functions with bodies were detected, so there is no step-by-step walkthrough for this codebase.", ""]
    pages["walkthrough"] = "\n".join(w)

    # ----------------------------------------------------------- API reference
    r = ["# API Reference", "", "Public classes and functions in the most important source files, "
         "ordered by importance.", ""]
    shown = 0
    for f in project.ranked_files():
        public = [s for s in f.symbols if s.exported]
        if not public:
            continue
        shown += 1
        if shown > 40:
            break
        link = source_link(project, f.path)
        r += [f"## `{f.path}`", ""]
        summary = n.file_summaries.get(f.path) or f.doc
        if summary:
            r += [summary, ""]
        if link:
            r += [f"[View source]({link})", ""]
        by_parent: dict[str | None, list] = defaultdict(list)
        for s in public:
            by_parent[s.parent].append(s)
        for s in by_parent.get(None, [])[:30]:
            r += [f"### {s.kind} `{s.name}`", "", _code(s.signature or s.name, f.language), ""]
            if s.doc:
                r += [s.doc, ""]
            members = by_parent.get(s.name, [])
            if members:
                r += ["| Member | Description |", "|---|---|"]
                r += [f"| `{_esc(m.signature or m.name)[:140]}` | {_esc(m.doc)} |" for m in members[:30]]
                r.append("")
        orphans = [s for p, ss in by_parent.items() if p and p not in {x.name for x in by_parent.get(None, [])} for s in ss]
        if orphans:
            r += ["| Member | Description |", "|---|---|"]
            r += [f"| `{_esc((m.parent + '.') if m.parent else '')}{_esc(m.name)}` | {_esc(m.doc)} |" for m in orphans[:30]]
            r.append("")
    if shown == 0:
        r += ["No public symbols were detected."]
    pages["api-reference"] = "\n".join(r)

    # ------------------------------------------------------------ dependencies
    d = ["# Dependencies", ""]
    if project.frameworks:
        d += ["## Frameworks & notable libraries", "", ", ".join(project.frameworks), ""]
    for title, bucket in (("Runtime", project.dependencies), ("Development", project.dev_dependencies)):
        for eco, names in bucket.items():
            if names:
                d += [f"## {title} — {eco}", "", *[f"- `{x}`" for x in sorted(names, key=str.lower)], ""]
    if len(d) == 2:
        d += ["No dependency manifests were found."]
    pages["dependencies"] = "\n".join(d)

    # ------------------------------------------------------------------ stats
    s = ["# Project Stats", "", *_img(images, "stats", "By the numbers"), "## Languages", "", "| Language | Lines of code | Share |", "|---|---:|---:|"]
    total = sum(project.languages.values()) or 1
    s += [f"| {l} | {c:,} | {100 * c / total:.1f}% |" for l, c in project.languages.items()]
    s += ["", "## Largest areas", "", "| Directory | Lines of code |", "|---|---:|"]
    s += [f"| `{k}` | {v:,} |" for k, v in list(project.directories.items())[:15]]
    s += ["", "## Most important files", "", "| File | LOC | Symbols | Imported by |", "|---|---:|---:|---:|"]
    indeg = defaultdict(int)
    for _, t in project.module_graph:
        indeg[t] += 1
    s += [f"| `{f.path}` | {f.code_lines:,} | {len(f.symbols)} | {indeg[f.path]} |" for f in project.ranked_files()[:15]]
    if project.git.commits:
        g = project.git
        s += ["", "## Git history", "", f"- Commits analyzed: {g.commits:,}", f"- Contributors: {g.contributors}",
              f"- First commit in history: {g.first_commit}", f"- Last commit: {g.last_commit}"]
    s += ["", f"*Generated by repo2demo ({n.generated_by}).*"]
    pages["project-stats"] = "\n".join(s)
    return pages


SITE_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }} · {{ name }} docs</title>
<link rel="stylesheet" href="style.css">
</head><body>
<aside><div class="brand">{{ name }}</div><div class="tag">{{ tagline }}</div>
<nav>{% for slug, t in pages %}<a href="{{ slug }}.html" class="{{ 'active' if slug == current else '' }}">{{ t }}</a>{% endfor %}</nav>
<div class="foot">Generated by repo2demo</div></aside>
<main><article>{{ body | safe }}</article></main>
{% if has_mermaid %}<script type="module">
import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
mermaid.initialize({ startOnLoad: false, theme: "dark" }); mermaid.run();
</script>{% endif %}
</body></html>"""

SITE_CSS = """
*{box-sizing:border-box}body{margin:0;display:flex;min-height:100vh;background:%(bg)s;color:%(text)s;
font:16px/1.65 Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
aside{width:270px;flex-shrink:0;background:%(bg2)s;padding:28px 22px;position:sticky;top:0;height:100vh;overflow:auto;border-right:1px solid #ffffff12}
.brand{font-weight:800;font-size:22px;color:%(accent)s}.tag{color:%(muted)s;font-size:13px;margin:6px 0 24px}
nav a{display:block;color:%(text)s;text-decoration:none;padding:8px 12px;border-radius:8px;margin:2px 0}
nav a:hover{background:#ffffff0d}nav a.active{background:%(surface)s;color:%(accent)s;font-weight:600}
.foot{color:%(muted)s;font-size:12px;margin-top:32px}
main{flex:1;padding:48px clamp(20px,5vw,72px);max-width:1100px}
h1{font-size:2.2em;margin-top:0}h1,h2,h3{line-height:1.25}h2{margin-top:2em;border-bottom:1px solid #ffffff14;padding-bottom:.3em}
a{color:%(accent2)s}blockquote{margin:0;padding:12px 18px;border-left:4px solid %(accent)s;background:%(surface)s;border-radius:0 8px 8px 0;font-size:1.1em}
code{font-family:"JetBrains Mono",ui-monospace,Menlo,Consolas,monospace;font-size:.9em;background:#ffffff10;padding:.1em .35em;border-radius:4px}
pre{background:#0a0e1a;border:1px solid #ffffff14;padding:16px;border-radius:10px;overflow:auto}pre code{background:none;padding:0}
table{border-collapse:collapse;width:100%%;margin:1em 0;font-size:.95em}th,td{border:1px solid #ffffff1a;padding:8px 10px;text-align:left;vertical-align:top}
th{background:%(surface)s}.mermaid{background:%(surface)s;border-radius:12px;padding:16px;margin:1em 0;white-space:pre;font-family:ui-monospace,monospace;font-size:13px;overflow:auto}
article img{max-width:100%%;border-radius:14px;border:1px solid #ffffff14;margin:.5em 0 1em;box-shadow:0 10px 40px #0006}
@media(max-width:800px){body{display:block}aside{width:auto;height:auto;position:static}}
"""


def build_site(pages: dict[str, str], n: Narrative, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    env = Environment(autoescape=select_autoescape(["html"]))
    tpl = env.from_string(SITE_TEMPLATE)
    css = SITE_CSS % {"bg": theme.BG, "bg2": theme.BG_2, "text": theme.TEXT, "accent": theme.ACCENT,
                      "accent2": theme.ACCENT_2, "muted": theme.MUTED, "surface": theme.SURFACE}
    css += HtmlFormatter(style="monokai").get_style_defs(".codehilite")
    (out / "style.css").write_text(css, encoding="utf-8")
    titles = dict(PAGES)
    for slug, text in pages.items():
        text = re.sub(r"```mermaid\n(.*?)```",
                      lambda m: f'\n<div class="mermaid">\n{html.escape(m.group(1))}</div>\n', text, flags=re.S)
        body = md.markdown(
            re.sub(r"\]\(([\w-]+)\.md\)", r"](\1.html)", text),
            extensions=["fenced_code", "tables", "toc", "codehilite", "sane_lists"],
            extension_configs={"codehilite": {"guess_lang": False, "css_class": "codehilite"}},
        )
        (out / f"{slug}.html").write_text(tpl.render(
            title=titles.get(slug, slug), name=n.name, tagline=n.tagline, pages=PAGES, current=slug, body=body,
            has_mermaid='class="mermaid"' in body), encoding="utf-8")


def build_docs(project: Project, n: Narrative, out_dir: Path, images_dir: Path | None = None,
               images: dict[str, str] | None = None) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_dir = out_dir / "markdown"
    md_dir.mkdir(exist_ok=True)
    images = images or {}
    if images and images_dir:
        for sub in (md_dir / "images", out_dir / "site" / "images"):
            sub.mkdir(parents=True, exist_ok=True)
            for name in images.values():
                shutil.copy2(images_dir / name, sub / name)
    (out_dir / "architecture.mmd").write_text(components_mermaid(n) + "\n", encoding="utf-8")
    pages = build_markdown(project, n, images)
    for slug, text in pages.items():
        (md_dir / f"{slug}.md").write_text(text + "\n", encoding="utf-8")
    combined = "\n\n---\n\n".join(re.sub(r"\]\(([\w-]+)\.md\)", r"](#\1)", pages[s]) for s, _ in PAGES)
    combined = combined.replace("](images/", "](markdown/images/")
    (out_dir / "DOCUMENTATION.md").write_text(combined + "\n", encoding="utf-8")
    (out_dir / "mkdocs.yml").write_text(
        f"site_name: {n.name}\ndocs_dir: markdown\ntheme:\n  name: material\n  palette:\n    scheme: slate\n"
        "markdown_extensions:\n  - tables\n  - admonition\n  - pymdownx.superfences:\n      custom_fences:\n"
        "        - name: mermaid\n          class: mermaid\n          format: !!python/name:pymdownx.superfences.fence_code_format\n"
        "nav:\n" + "".join(f"  - {t}: {s}.md\n" for s, t in PAGES), encoding="utf-8")
    build_site(pages, n, out_dir / "site")
    outputs = {"site": "docs/site/index.html", "markdown": "docs/DOCUMENTATION.md"}
    if shutil.which("pandoc"):
        try:
            subprocess.run(["pandoc", "DOCUMENTATION.md", "-f", "gfm", "-o", "documentation.docx",
                            "--resource-path", str(out_dir), "--metadata", f"title={n.name}"],
                           check=True, capture_output=True, timeout=180, cwd=str(out_dir))
            outputs["docx"] = "docs/documentation.docx"
        except (subprocess.SubprocessError, OSError):
            pass
    return outputs
