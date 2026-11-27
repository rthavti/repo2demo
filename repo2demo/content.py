"""Turn a static :class:`Project` analysis into a narrative used by every generator.

Two strategies share one schema:

* **heuristic** – zero-network, built from README sections, manifests, docstrings,
  the import graph and file ranking. Always runs and fills every field.
* **LLM** (Claude or a local Ollama model) – a map/reduce pass that reads the most
  important source files, summarizes each one, then synthesizes the project story.
  LLM output overrides heuristic fields only when it is present and well-formed.
"""
from __future__ import annotations

import json
import logging
import posixpath
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .analyzer import is_aux
from .analyzer.model import FileInfo, Project
from .llm import LLM, LLMError

log = logging.getLogger(__name__)

SCENE_ORDER = ["intro", "problem", "stats", "architecture", "features", "code", "quickstart", "outro"]
SCENE_SHARE = {"intro": .10, "problem": .14, "stats": .12, "architecture": .17, "features": .17,
               "code": .15, "quickstart": .09, "outro": .06}
WORDS_PER_SECOND = 2.4


@dataclass
class Feature:
    title: str
    description: str = ""


@dataclass
class Component:
    name: str
    responsibility: str = ""
    files: list[str] = field(default_factory=list)
    lines: int = 0
    depends_on: list[str] = field(default_factory=list)


@dataclass
class Step:
    title: str
    command: str = ""


@dataclass
class CodeExample:
    title: str
    code: str
    language: str = "bash"


@dataclass
class Highlight:
    file: str
    symbol: str
    start: int
    end: int
    code: str
    language: str
    explanation: str = ""


@dataclass
class Scene:
    id: str
    title: str
    narration: str
    bullets: list[str] = field(default_factory=list)


@dataclass
class Narrative:
    name: str
    tagline: str
    summary: str
    problem: str
    audience: str
    features: list[Feature]
    components: list[Component]
    data_flow: list[str]
    tech_stack: list[str]
    getting_started: list[Step]
    usage: list[CodeExample]
    file_summaries: dict[str, str]
    highlight: Highlight | None
    scenes: list[Scene]
    generated_by: str = "heuristic"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def scene(self, sid: str) -> Scene | None:
        return next((s for s in self.scenes if s.id == sid), None)


# =============================================================================
# README helpers
# =============================================================================
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def readme_sections(readme: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, body) pairs. Setext headings are supported."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    lines = readme.splitlines()
    in_code = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            in_code = not in_code
        m = _HEADING.match(line) if not in_code else None
        if m:
            sections.append((m.group(2).strip(), []))
        elif not in_code and i + 1 < len(lines) and line.strip() and re.fullmatch(r"(=+|-+)\s*", lines[i + 1]) \
                and not line.startswith(("|", "-", "*")):
            sections.append((line.strip(), []))
            i += 1
        else:
            sections[-1][1].append(line)
        i += 1
    return [(h, "\n".join(b).strip()) for h, b in sections]


def clean_md(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*_`]{1,3}", "", text)
    text = re.sub(r":[a-z_]+:", "", text)  # emoji shortcodes and rST roles (:class:)
    return re.sub(r"\s+", " ", text).strip()


def first_paragraph(body: str) -> str:
    para: list[str] = []
    in_code = False
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("```"):
            in_code = not in_code
            if para:
                break
            continue
        if in_code:
            continue
        if not s:
            if para:
                break
            continue
        if s.startswith(("![", "[![", "<", "|", "#")):
            continue
        if re.match(r"^[-*+]\s|^\d+\.\s", s):
            if para:
                break
            continue
        para.append(s)
    return clean_md(" ".join(para))


def bullets(body: str, limit: int = 8) -> list[str]:
    out = []
    for line in body.splitlines():
        m = re.match(r"^\s{0,3}(?:[-*+]|\d+\.)\s+(.+)", line)
        if m:
            t = clean_md(m.group(1))
            if 3 < len(t) < 240:
                out.append(t)
        if len(out) >= limit:
            break
    return out


def code_blocks(body: str) -> list[tuple[str, str]]:
    return [(m.group(1) or "", m.group(2).strip("\n"))
            for m in re.finditer(r"```([\w+-]*)[^\n]*\n(.*?)```", body, re.S)]


def _find_section(sections: list[tuple[str, str]], *keys: str) -> str:
    for h, body in sections:
        hl = h.lower()
        if any(k in hl for k in keys) and body:
            return body
    return ""


# =============================================================================
# Components & highlight
# =============================================================================
def _titleize(s: str) -> str:
    s = re.sub(r"[_\-]+", " ", posixpath.splitext(s)[0])
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    return " ".join(w if w.isupper() else w.capitalize() for w in s.split()) or s


def component_key(path: str, depth: int) -> str:
    parts = path.split("/")
    if len(parts) <= depth:
        return "/".join(parts[:-1]) or "(root)"
    return "/".join(parts[:depth])


def choose_component_depth(project: Project) -> int:
    """Go one level deeper while a single directory holds most of the code."""
    files = project.ranked_files()
    depth = 1
    for _ in range(3):
        c = Counter()
        for f in files:
            c[component_key(f.path, depth)] += f.code_lines
        total = sum(c.values()) or 1
        top, top_lines = (c.most_common(1) or [("", 0)])[0]
        if top_lines / total > 0.7 and any(f.path.count("/") >= depth for f in files if f.path.startswith(top + "/")):
            depth += 1
        else:
            break
    return depth


def _describe_files(files: list[FileInfo]) -> str:
    package_docs = ("__init__.py", "index.js", "index.ts", "mod.rs", "lib.rs", "doc.go")
    ordered = sorted(files, key=lambda f: 0 if posixpath.basename(f.path) in package_docs else 1)
    for f in ordered:
        if f.doc and len(f.doc) > 12:
            return clean_md(f.doc).rstrip(".:") + "."
    names = []
    for f in files:
        for s in f.symbols:
            if s.exported and s.kind in {"class", "struct", "interface", "function", "trait"} and s.name not in names:
                names.append(s.name)
    if names:
        return "Defines " + ", ".join(names[:4]) + ("." if len(names) <= 4 else ", and more.")
    langs = Counter(f.language for f in files).most_common(1)
    return f"{langs[0][0]} sources." if langs else ""


def build_components(project: Project, limit: int = 7) -> list[Component]:
    core_files = [f for f in project.ranked_files() if not is_aux(f.path)] or project.ranked_files()
    depth = choose_component_depth(project)
    groups: dict[str, list[FileInfo]] = defaultdict(list)
    for f in core_files:
        groups[component_key(f.path, depth)].append(f)
    groups = {k: v for k, v in groups.items() if sum(f.code_lines for f in v) >= 10} or groups
    # A flat package (e.g. lib/*.js) gives one big group: split it per file instead.
    if len(groups) < 3:
        big_key, big = max(groups.items(), key=lambda kv: sum(f.code_lines for f in kv[1]))
        if len(big) >= 3:
            del groups[big_key]
            for f in big[:limit]:
                if f.code_lines >= 10:
                    groups[f.path] = [f]
    file_to_comp = {f.path: k for k, fs in groups.items() for f in fs}
    deps: dict[str, Counter] = defaultdict(Counter)
    for a, b in project.module_graph:
        ca, cb = file_to_comp.get(a), file_to_comp.get(b)
        if ca and cb and ca != cb:
            deps[ca][cb] += 1
    ranked = sorted(groups.items(), key=lambda kv: -(sum(f.score for f in kv[1][:5]) + 0.002 * sum(f.code_lines for f in kv[1])))
    keep = {k for k, _ in ranked[:limit]}
    comps = []
    for key, files in ranked[:limit]:
        name = _titleize(posixpath.basename(key)) if key != "(root)" else "Root Modules"
        if any(k != key and k.startswith(key + "/") for k in keep):
            name += " Core"
        comps.append(Component(
            name=name, responsibility=_describe_files(files), files=[f.path for f in files[:6]],
            lines=sum(f.code_lines for f in files),
            depends_on=[d for d, _ in deps[key].most_common(4) if d in keep],
        ))
    names = {k: c.name for (k, _), c in zip(ranked[:limit], comps)}
    for c in comps:
        c.depends_on = [names[d] for d in c.depends_on]
    return comps


def pick_highlight(project: Project, prefer: tuple[str, str] | None = None,
                   min_lines: int = 6, max_lines: int = 20) -> Highlight | None:
    root = Path(project.root)
    candidates = []
    pref_file, pref_sym = prefer or ("", "")
    for rank, f in enumerate([f for f in project.ranked_files() if not is_aux(f.path)][:25] or project.ranked_files()[:25]):
        for s in f.symbols:
            if s.kind not in {"function", "method"} or not s.end_line or s.name.startswith("_"):
                continue
            length = s.end_line - s.line + 1
            score = (25 - rank) + (3 if s.doc else 0) - abs(length - 14) * 0.4
            score += 2 if s.kind == "function" else 0
            if f.path == pref_file and s.name == pref_sym:
                score += 1000
            candidates.append((score, f, s))
    if not candidates:  # fall back to the top of the best file
        for f in project.ranked_files()[:3]:
            try:
                lines = (root / f.path).read_text(errors="ignore").splitlines()
            except OSError:
                continue
            start = next((i for i, l in enumerate(lines) if l.strip() and not l.lstrip().startswith(("#", "//", "import", "from", "package", "use "))), 0)
            code = "\n".join(lines[start:start + max_lines]).rstrip()
            if code:
                return Highlight(f.path, posixpath.basename(f.path), start + 1, start + max_lines, code, f.language)
        return None
    candidates.sort(key=lambda c: -c[0])
    _, f, s = candidates[0]
    try:
        lines = (root / f.path).read_text(errors="ignore").splitlines()
    except OSError:
        return None
    start = s.line - 1
    while start > 0 and lines[start - 1].lstrip().startswith("@"):
        start -= 1
    end = min(s.end_line or start + max_lines, start + max_lines)
    snippet = lines[start:end]
    # dedent
    indent = min((len(l) - len(l.lstrip()) for l in snippet if l.strip()), default=0)
    code = "\n".join(l[indent:] for l in snippet).rstrip()
    if (s.end_line or 0) > end:
        code += "\n    ..." if f.language == "Python" else "\n  // ..."
    label = f"{s.parent}.{s.name}" if s.parent else s.name
    return Highlight(f.path, label, start + 1, end, code, f.language, s.doc)


# =============================================================================
# Heuristic narrative
# =============================================================================
INSTALL_BY_ECOSYSTEM = {
    "npm": [Step("Install dependencies", "npm install")],
    "pip": [Step("Install dependencies", "pip install -r requirements.txt")],
    "go": [Step("Build", "go build ./...")],
    "cargo": [Step("Build", "cargo build --release")],
    "maven": [Step("Build", "mvn package")],
    "gradle": [Step("Build", "./gradlew build")],
    "gem": [Step("Install dependencies", "bundle install")],
    "composer": [Step("Install dependencies", "composer install")],
    "pub": [Step("Install dependencies", "flutter pub get")],
}


def _clone_url(project: Project) -> str:
    remote = project.git.remote or (project.source if project.source.startswith(("http", "git@")) else "")
    remote = re.sub(r"https://[^@/]+@", "https://", remote)
    return remote.split("/tree/")[0]


def heuristic_getting_started(project: Project, sections: list[tuple[str, str]]) -> tuple[list[Step], list[CodeExample]]:
    steps: list[Step] = []
    url = _clone_url(project)
    if url:
        folder = posixpath.basename(url).removesuffix(".git")
        steps.append(Step("Clone the repository", f"git clone {url}\ncd {folder}"))
    install_body = _find_section(sections, "install", "getting started", "quick start", "quickstart", "setup", "build")
    readme_steps = [c for lang, c in code_blocks(install_body) if lang in {"", "bash", "sh", "shell", "console", "zsh", "powershell", "cmd"}]
    if readme_steps:
        for i, c in enumerate(readme_steps[:3]):
            c = "\n".join(l.lstrip("$ ") for l in c.splitlines())
            if url and "git clone" in c:
                continue
            steps.append(Step("Install" if i == 0 else "Run", c[:400]))
    else:
        for eco in project.dependencies.keys() | project.dev_dependencies.keys():
            for st in INSTALL_BY_ECOSYSTEM.get(eco, []):
                if eco == "pip" and not (Path(project.root) / "requirements.txt").exists():
                    st = Step("Install", "pip install -e .")
                steps.append(st)
        run = next((k for k in project.scripts if k.endswith((" dev", " start", " serve"))), None)
        if run:
            steps.append(Step("Run", run))
        elif project.scripts and "pip" in project.dependencies:
            steps.append(Step("Run", f"{next(iter(project.scripts))} --help"))
        elif project.entry_points:
            ep = project.entry_points[0]
            f = project.file(ep)
            cmd = {"Python": f"python {ep}", "Go": "go run .", "Rust": "cargo run",
                   "JavaScript": f"node {ep}", "TypeScript": f"npx tsx {ep}"}.get(f.language if f else "", "")
            if cmd:
                steps.append(Step("Run", cmd))
    if project.has_tests:
        test_cmd = next((k for k in project.scripts if k.endswith(" test")), None)
        if not test_cmd:
            eco = set(project.dependencies) | set(project.dev_dependencies)
            test_cmd = ("pytest" if "pip" in eco or project.primary_language == "Python" else
                        "go test ./..." if "go" in eco else "cargo test" if "cargo" in eco else
                        "npm test" if "npm" in eco else "")
        if test_cmd:
            steps.append(Step("Run the tests", test_cmd))

    usage_body = _find_section(sections, "usage", "example", "how to use", "quick start", "getting started", "tutorial")
    usage = [CodeExample(f"Example {i + 1}", c[:1200], lang or "bash")
             for i, (lang, c) in enumerate(code_blocks(usage_body)[:3])]
    return steps[:6], usage


def _stack(project: Project) -> list[str]:
    stack = list(project.languages)[:3]
    for fw in project.frameworks:
        if fw not in stack:
            stack.append(fw)
    if project.has_docker:
        stack.append("Docker")
    stack.extend(project.ci_systems)
    return stack[:10]


def _sentence(text: str, max_words: int) -> str:
    """Trim to whole sentences within ``max_words``; never leave a dangling fragment."""
    words = text.split()
    if len(words) <= max_words:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    out: list[str] = []
    count = 0
    for sent in sentences:
        n = len(sent.split())
        if out and count + n > max_words:
            break
        out.append(sent)
        count += n
    result = " ".join(out)
    if len(result.split()) > max_words * 2:  # one giant sentence: cut at a clause boundary
        cut = " ".join(result.split()[: max_words * 2])
        idx = max(cut.rfind(", "), cut.rfind("; "), cut.rfind(" — "))
        result = (cut[:idx] if idx > len(cut) * 0.4 else cut).rstrip(",;: ") + "."
    return result


def word_budget(scene_id: str, duration: float) -> int:
    return max(8, int(duration * SCENE_SHARE[scene_id] * WORDS_PER_SECOND))


def heuristic_narrative(project: Project, duration: float = 60) -> Narrative:
    sections = readme_sections(project.readme)
    desc = clean_md(project.description) if project.description else ""
    intro_par = first_paragraph(sections[0][1]) if sections else ""
    if not intro_par and len(sections) > 1:
        intro_par = first_paragraph(sections[1][1])
    lang = project.primary_language
    tagline = _sentence(desc or intro_par or f"A {lang} project", 16).rstrip(".")
    if len(tagline) > 110:
        tagline = tagline[:107].rsplit(" ", 1)[0] + "…"
    if intro_par.endswith(":"):  # "It produces:" followed by a list
        items = bullets(sections[0][1] if sections else "", 4)
        intro_par = desc or (intro_par.rstrip(":") + ": " + "; ".join(i.rstrip(".") for i in items) + "." if items else "")
    summary = intro_par or desc or (
        f"{project.name} is a {lang} codebase with {len(project.source_files())} source files "
        f"and about {project.total_lines:,} lines of code.")
    why = _find_section(sections, "why", "motivation", "about", "overview", "introduction", "what is", "background")
    problem = first_paragraph(why) if why else ""
    if not problem or problem == summary:
        paras = [p for p in re.split(r"\n\s*\n", sections[0][1] if sections else "") if p.strip()]
        second = first_paragraph(paras[1]) if len(paras) > 1 else ""
        problem = second if second and second != summary and len(second) > 40 else summary

    feat_body = _find_section(sections, "feature", "highlight", "what it does", "capabilit", "key ", "benefit")
    components = build_components(project)
    feats = [Feature(*_split_feature(b)) for b in bullets(feat_body, 8)] if feat_body else []
    if len(feats) < 3:
        for c in components:
            if len(feats) >= 6:
                break
            feats.append(Feature(c.name, c.responsibility))
    if project.has_tests and len(feats) < 6:
        n = sum(1 for f in project.files if f.is_test)
        feats.append(Feature("Tested", f"{n} test file{'s' if n != 1 else ''} in the repository."))

    flow = []
    by_name = {c.name: c for c in components}
    if components:
        start = next((c for c in components if any(p in project.entry_points for p in c.files)), components[0])
        seen = {start.name}
        flow.append(f"{start.name}: {start.responsibility}".rstrip(": "))
        frontier = list(start.depends_on)
        while frontier and len(flow) < 5:
            n = frontier.pop(0)
            if n in seen or n not in by_name:
                continue
            seen.add(n)
            flow.append(f"{n}: {by_name[n].responsibility}".rstrip(": "))
            frontier.extend(by_name[n].depends_on)

    steps, usage = heuristic_getting_started(project, sections)
    file_summaries = {}
    for f in project.ranked_files()[:80]:
        d = _describe_files([f])
        if d:
            file_summaries[f.path] = d
    shells = {"", "bash", "sh", "shell", "console", "zsh", "powershell", "cmd", "text"}
    if not any(u.language.lower() not in shells for u in usage):  # add a real code sample from the README
        for lang_, code in code_blocks(project.readme):
            if lang_.lower() in {"js", "javascript", "ts", "typescript", "python", "py", "go", "rust", "rs", "java",
                                 "ruby", "rb", "php", "csharp", "cs", "kotlin", "swift"} and 2 <= code.count("\n") <= 18:
                usage.insert(0, CodeExample("Example", code, lang_))
                usage = usage[:3]
                break
    highlight = pick_highlight(project)
    if highlight and len(highlight.explanation.split()) < 4:
        highlight.explanation = ""
    if highlight and not highlight.explanation:
        highlight.explanation = "It sits at the heart of one of the most connected modules in the codebase."

    narr = Narrative(
        name=project.name, tagline=tagline, summary=summary, problem=problem,
        audience=f"Developers working with {lang}" + (f" and {project.runtime_frameworks()[0]}" if project.runtime_frameworks() else ""),
        features=feats[:6], components=components, data_flow=flow, tech_stack=_stack(project),
        getting_started=steps, usage=usage, file_summaries=file_summaries, highlight=highlight, scenes=[],
    )
    narr.scenes = heuristic_scenes(project, narr, duration)
    return narr


def _split_feature(text: str) -> tuple[str, str]:
    for sep in (" — ", " – ", " - ", ": "):
        if sep in text:
            a, b = text.split(sep, 1)
            if 2 < len(a) < 60:
                return a.strip(), b.strip()
    words = text.split()
    if len(words) <= 7:
        return text, ""
    return " ".join(words[:5]).rstrip(",.;") + "…", text


def heuristic_scenes(project: Project, n: Narrative, duration: float) -> list[Scene]:
    langs = list(project.languages.items())
    lang_text = _join([l for l, _ in langs[:3]]) or "code"
    runtime_fw = [fw for fw in project.runtime_frameworks() if fw not in {"TypeScript", "pytest", "Jest", "Vitest", "Mocha"}]
    comps = [c.name for c in n.components[:4]]
    feats = [f.title.rstrip("…") for f in n.features[:4]]
    hl = n.highlight
    texts = {
        "intro": f"Meet {n.name}. {n.tagline}.",
        "problem": n.problem,
        "stats": (f"The codebase spans {len(project.source_files())} source files and about "
                  f"{_round(project.total_lines)} lines of {lang_text}"
                  + (f", built with {_join(runtime_fw[:2])}" if runtime_fw else "") + "."),
        "architecture": ("Its main building blocks are " + _join(comps) + ". "
                         + (n.components[0].name + " " + _lower_first(n.components[0].responsibility) if n.components else "")),
        "features": ("Highlights include " + _join(feats) + ". "
                     + (f"{n.features[0].title.rstrip('…')}: {n.features[0].description}" if n.features and n.features[0].description else "")
                     ) if feats else "Here is what it can do.",
        "code": (f"Here is {hl.symbol} from {posixpath.basename(hl.file)}. {hl.explanation}" if hl else
                 "Here is a look at the code."),
        "quickstart": (f"Getting started takes {len(n.getting_started)} short steps, starting with "
                       f"{n.getting_started[0].title.lower()}." if n.getting_started else "Getting started takes just a few commands."),
        "outro": f"That's {n.name}. Read the docs and try it today.",
    }
    titles = {"intro": n.name, "problem": "Why it exists", "stats": "By the numbers",
              "architecture": "Architecture", "features": "Key features", "code": "Under the hood",
              "quickstart": "Get started", "outro": n.name}
    scenes = []
    for sid in SCENE_ORDER:
        scenes.append(Scene(sid, titles[sid], _sentence(clean_md(texts[sid]), word_budget(sid, duration))))
    return scenes


def _lower_first(s: str) -> str:
    return s[:1].lower() + s[1:] if s and not s[:2].isupper() else s


def _join(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _round(n: int) -> str:
    if n >= 10_000:
        return f"{round(n / 1000):,} thousand"
    if n >= 1000:
        return f"{n / 1000:.1f} thousand".replace(".0 ", " ")
    return str(n)


# =============================================================================
# LLM narrative (map / reduce)
# =============================================================================
SYSTEM = ("You are a principal engineer and technical writer. You read source code carefully and describe "
          "what it actually does — never invent features that the code does not support. Be concrete, use the "
          "project's own names, and write for a developer audience.")


def project_digest(project: Project, max_tree: int = 250, readme_chars: int = 8000) -> str:
    tree = "\n".join(f"{f.path} ({f.code_lines} loc){' [entry]' if f.is_entry else ''}{' [test]' if f.is_test else ''}"
                     for f in sorted(project.files, key=lambda f: f.path)[:max_tree])
    deps = {k: v[:40] for k, v in project.dependencies.items()}
    return (f"# Project: {project.name}\nSource: {project.source}\nDescription: {project.description}\n"
            f"Languages (code lines): {json.dumps(project.languages)}\nFrameworks: {', '.join(project.frameworks)}\n"
            f"Dependencies: {json.dumps(deps)}\nScripts: {json.dumps(dict(list(project.scripts.items())[:20]))}\n"
            f"Entry points: {project.entry_points}\nTests: {project.has_tests}, Docker: {project.has_docker}, "
            f"CI: {project.ci_systems}\nGit: {project.git.commits} commits, {project.git.contributors} contributors\n\n"
            f"## File tree\n{tree}\n\n## README (truncated)\n{project.readme[:readme_chars]}\n")


def _file_batches(project: Project, max_files: int, per_file_chars: int, batch_chars: int) -> list[list[tuple[str, str]]]:
    root = Path(project.root)
    batches: list[list[tuple[str, str]]] = [[]]
    size = 0
    for f in project.ranked_files()[:max_files]:
        try:
            text = (root / f.path).read_text(errors="ignore")
        except OSError:
            continue
        if len(text) > per_file_chars:
            text = text[:per_file_chars] + "\n... [truncated]"
        if size + len(text) > batch_chars and batches[-1]:
            batches.append([])
            size = 0
        batches[-1].append((f.path, text))
        size += len(text)
    return [b for b in batches if b]


MAP_PROMPT = """Summarize each source file below from the project "{name}".
For every file return what it is responsible for (1-2 sentences, concrete) and its most important symbols.

Return JSON: {{"files": {{"<path>": {{"summary": "...", "key_symbols": ["..."], "role": "entrypoint|core|api|ui|data|util|config|test|other"}}}}}}

{files}"""

REDUCE_PROMPT = """Using the project digest and the per-file summaries, describe the project "{name}" for its
documentation, a slide deck and a {duration:.0f}-second narrated demo video.

{digest}

## Per-file summaries
{summaries}

Return JSON with exactly these keys:
{{
  "tagline": "max 12 words, what it is",
  "summary": "3-4 sentence overview of what the project does and how",
  "problem": "2-3 sentences: the problem it solves / why it exists",
  "audience": "who it is for, one phrase",
  "features": [{{"title": "2-5 words", "description": "one sentence grounded in the code"}}],   // 4-6 items
  "components": [{{"name": "...", "responsibility": "one sentence", "files": ["paths"], "depends_on": ["component names"]}}], // 3-7 items
  "data_flow": ["step 1 ...", "step 2 ..."],  // 3-6 steps describing how a request/input flows through the system
  "tech_stack": ["..."],
  "getting_started": [{{"title": "...", "command": "shell command(s) that really exist for this repo"}}], // 2-5
  "usage": [{{"title": "...", "code": "...", "language": "bash|python|..."}}], // 0-3 realistic examples
  "highlight": {{"file": "path of the single most illustrative file", "symbol": "function or method name in it", "explanation": "one sentence"}},
  "narration": {{{narration_spec}}}
}}
Narration lines are spoken aloud by a text-to-speech voice: plain sentences, no markdown, no code symbols,
no URLs, spell out abbreviations if awkward. Respect each word limit strictly."""


def llm_narrative(project: Project, llm: LLM, duration: float = 60, max_files: int = 60,
                  progress: Callable[[str], None] | None = None) -> Narrative:
    base = heuristic_narrative(project, duration)
    say = progress or (lambda m: None)
    batches = _file_batches(project, max_files=max_files, per_file_chars=14_000, batch_chars=70_000)
    summaries: dict[str, dict] = {}

    def run_batch(batch):
        files_txt = "\n\n".join(f"=== FILE: {p} ===\n{t}" for p, t in batch)
        return llm.complete_json(SYSTEM, MAP_PROMPT.format(name=project.name, files=files_txt), max_tokens=4000)

    say(f"Reading {sum(len(b) for b in batches)} key files in {len(batches)} batch(es) with {llm.label}")
    workers = 4 if llm.provider == "anthropic" else 1
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_safe(run_batch), batches)):
            if isinstance(res, Exception):
                base.warnings.append(f"file summary batch {i + 1} failed: {res}")
                continue
            for path, info in (res.get("files") or {}).items():
                if isinstance(info, dict):
                    summaries[path] = info
            say(f"Summarized batch {i + 1}/{len(batches)}")

    spec = ", ".join(f'"{sid}": "max {word_budget(sid, duration)} words"' for sid in SCENE_ORDER)
    summ_txt = "\n".join(f"- {p}: {i.get('summary', '')} (symbols: {', '.join(i.get('key_symbols', [])[:6])})"
                         for p, i in summaries.items())
    say("Synthesizing the project story")
    try:
        data = llm.complete_json(SYSTEM, REDUCE_PROMPT.format(
            name=project.name, duration=duration, digest=project_digest(project),
            summaries=summ_txt or "(none)", narration_spec=spec), max_tokens=8000)
    except (LLMError, ValueError) as e:
        base.warnings.append(f"LLM synthesis failed, using heuristic content: {e}")
        for p, i in summaries.items():
            if i.get("summary"):
                base.file_summaries[p] = i["summary"]
        return base
    return merge(project, base, data, summaries, llm.label, duration)


def _safe(fn):
    def inner(*a):
        try:
            return fn(*a)
        except Exception as e:  # noqa: BLE001 - surface as warning
            return e
    return inner


def _str(v: Any, default: str = "") -> str:
    return v.strip() if isinstance(v, str) and v.strip() else default


def merge(project: Project, base: Narrative, d: dict, summaries: dict, label: str, duration: float) -> Narrative:
    n = base
    n.generated_by = label
    n.tagline = _str(d.get("tagline"), n.tagline).rstrip(".")
    n.summary = _str(d.get("summary"), n.summary)
    n.problem = _str(d.get("problem"), n.problem)
    n.audience = _str(d.get("audience"), n.audience)
    feats = [Feature(_str(f.get("title")), _str(f.get("description"))) for f in d.get("features") or []
             if isinstance(f, dict) and _str(f.get("title"))]
    if len(feats) >= 2:
        n.features = feats[:6]
    comps = []
    known = {f.path for f in project.files}
    for c in d.get("components") or []:
        if isinstance(c, dict) and _str(c.get("name")):
            files = [p for p in c.get("files") or [] if p in known]
            lines = sum(project.file(p).code_lines for p in files if project.file(p))
            comps.append(Component(_str(c["name"]), _str(c.get("responsibility")), files, lines,
                                   [x for x in c.get("depends_on") or [] if isinstance(x, str)]))
    if len(comps) >= 2:
        n.components = comps[:7]
    flow = [_str(s) for s in d.get("data_flow") or [] if _str(s)]
    if flow:
        n.data_flow = flow[:6]
    stack = [_str(s) for s in d.get("tech_stack") or [] if _str(s)]
    if stack:
        n.tech_stack = stack[:10]
    steps = [Step(_str(s.get("title")), _str(s.get("command"))) for s in d.get("getting_started") or []
             if isinstance(s, dict) and _str(s.get("title"))]
    if steps:
        n.getting_started = steps[:6]
    usage = [CodeExample(_str(u.get("title"), "Example"), _str(u.get("code")), _str(u.get("language"), "bash"))
             for u in d.get("usage") or [] if isinstance(u, dict) and _str(u.get("code"))]
    if usage:
        n.usage = usage[:3]
    for p, i in summaries.items():
        if _str(i.get("summary")):
            n.file_summaries[p] = i["summary"].strip()
    hl = d.get("highlight") or {}
    if isinstance(hl, dict) and hl.get("file") in known:
        sym = _str(hl.get("symbol")).split(".")[-1].split("(")[0]
        h = pick_highlight(project, prefer=(hl["file"], sym))
        if h:
            h.explanation = _str(hl.get("explanation"), h.explanation)
            n.highlight = h
    n.scenes = heuristic_scenes(project, n, duration)
    narration = d.get("narration") or {}
    for s in n.scenes:
        t = _str(narration.get(s.id)) if isinstance(narration, dict) else ""
        if t:
            s.narration = _sentence(clean_md(t), int(word_budget(s.id, duration) * 1.2))
    return n


def build_narrative(project: Project, llm: LLM | None, duration: float = 60, max_files: int = 60,
                    progress: Callable[[str], None] | None = None) -> Narrative:
    if llm is None:
        return heuristic_narrative(project, duration)
    try:
        return llm_narrative(project, llm, duration, max_files, progress)
    except LLMError as e:
        n = heuristic_narrative(project, duration)
        n.warnings.append(f"LLM unavailable ({e}); used heuristic analysis")
        return n
