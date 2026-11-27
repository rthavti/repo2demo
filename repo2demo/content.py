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
from .english import describe_action, intro_sentence, join_list, lower_first, round_number, sequence
from .llm import LLM, LLMError

log = logging.getLogger(__name__)

# "tour" expands into tour1..tourN (one scene per implementation-walkthrough stop)
SCENE_PLAN = ["intro", "problem", "architecture", "flow", "tour", "features", "stats", "quickstart", "outro"]
SCENE_SHARE = {"intro": .07, "problem": .11, "architecture": .12, "flow": .10, "tour": .30, "features": .10,
               "stats": .06, "quickstart": .08, "outro": .06}
WORDS_PER_SECOND = 2.3
ENTRY_SYMBOLS = {"main", "run", "start", "serve", "app", "create_app", "createapp", "cli", "handle", "handler",
                 "execute", "process", "generate", "build", "render", "init", "bootstrap", "setup", "listen",
                 "dispatch", "route", "pipeline", "launch", "index"}


def scene_ids(n_tour: int, has_flow: bool = True) -> list[str]:
    out = []
    for sid in SCENE_PLAN:
        if sid == "tour":
            out.extend(f"tour{i + 1}" for i in range(n_tour))
        elif sid == "flow" and not has_flow:
            continue
        else:
            out.append(sid)
    return out


SCENE_ORDER = scene_ids(3)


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
class TourStop:
    """One stop of the implementation walkthrough: a real snippet plus what it does."""
    title: str
    file: str
    symbol: str
    start: int
    end: int
    code: str
    language: str
    explanation: str = ""
    narration: str = ""
    focus: list[list[int]] = field(default_factory=list)  # [[first, last], ...] 1-based lines within ``code``
    linked: bool = False  # True when this stop is reached by a call/import from the previous stop
    context: str = ""  # what the surrounding module does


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
    tour: list[TourStop] = field(default_factory=list)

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
    text = re.sub(r"\*{1,3}|`+", "", text)
    text = re.sub(r"(?<![\w])_{1,2}(?=\w)|(?<=\w)_{1,2}(?![\w])", "", text)  # _emphasis_ but keep snake_case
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
            d = re.sub(r"^[\w.-]+\s+[—–-]\s+", "", clean_md(f.doc))
            return d[:1].upper() + d[1:].rstrip(".:") + "."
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


def _read_lines(project: Project, path: str) -> list[str]:
    try:
        return (Path(project.root) / path).read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []


def extract_snippet(project: Project, f: FileInfo, s, max_lines: int = 22) -> Highlight | None:
    lines = _read_lines(project, f.path)
    if not lines:
        return None
    start = s.line - 1
    while start > 0 and lines[start - 1].lstrip().startswith("@"):
        start -= 1
    end = min(s.end_line or start + max_lines, start + max_lines, len(lines))
    snippet = lines[start:end]
    indent = min((len(l) - len(l.lstrip()) for l in snippet if l.strip()), default=0)
    code = "\n".join(l[indent:].expandtabs(4) for l in snippet).rstrip()
    if (s.end_line or 0) > end:
        code += "\n    ..." if f.language == "Python" else "\n  // ..."
    label = f"{s.parent}.{s.name}" if s.parent else s.name
    return Highlight(f.path, label, start + 1, end, code, f.language, s.doc)


def _candidates(f: FileInfo) -> list:
    return [s for s in f.symbols if s.kind in {"function", "method"} and s.end_line and s.exported
            and (s.end_line - s.line) >= 2]


def pick_highlight(project: Project, prefer: tuple[str, str] | None = None,
                   min_lines: int = 6, max_lines: int = 20) -> Highlight | None:
    candidates = []
    pref_file, pref_sym = prefer or ("", "")
    for rank, f in enumerate([f for f in project.ranked_files() if not is_aux(f.path)][:25] or project.ranked_files()[:25]):
        for s in _candidates(f):
            length = s.end_line - s.line + 1
            score = (25 - rank) + (3 if s.doc else 0) - abs(length - 14) * 0.4
            score += 2 if s.kind == "function" else 0
            if f.path == pref_file and s.name == pref_sym:
                score += 1000
            candidates.append((score, f, s))
    if not candidates:  # fall back to the top of the best file
        for f in project.ranked_files()[:3]:
            lines = _read_lines(project, f.path)
            start = next((i for i, l in enumerate(lines) if l.strip() and not l.lstrip().startswith(("#", "//", "import", "from", "package", "use "))), 0)
            code = "\n".join(lines[start:start + max_lines]).rstrip()
            if code:
                return Highlight(f.path, posixpath.basename(f.path), start + 1, start + max_lines, code, f.language)
        return None
    candidates.sort(key=lambda c: -c[0])
    _, f, s = candidates[0]
    return extract_snippet(project, f, s, max_lines)


GENERIC_NAMES = {"list", "get", "set", "add", "map", "open", "close", "read", "write", "format", "join", "split", "str",
                 "int", "len", "dict", "type", "next", "iter", "init", "new", "call", "send", "find", "keys", "items",
                 "values", "update", "copy", "pop", "push", "sort", "filter", "parse", "load", "save", "self", "this",
                 "data", "name", "path", "args", "kwargs", "value", "result", "error", "err", "file", "line", "text"}


def _best_symbol(f: FileInfo, referenced: set[str], prefer: str = ""):
    cands = _candidates(f)
    if not cands:
        return None

    def score(s):
        length = s.end_line - s.line + 1
        sc = 0.0
        if prefer and s.name == prefer:
            sc += 500
        if s.name in referenced:
            sc += 50
        if s.name.lower().lstrip("_") in ENTRY_SYMBOLS:
            sc += 20
        sc += 8 if s.doc and len(s.doc.split()) >= 3 else 0
        sc += 2 if s.kind == "function" else 0
        sc -= abs(length - 14) * 0.3
        sc -= 15 if length < 5 else 0
        return sc
    return max(cands, key=score)


def _focus_ranges(code: str, next_name: str = "") -> list[list[int]]:
    lines = code.splitlines()
    n = len(lines)
    if n == 0:
        return []
    sig_end = 1
    for i, l in enumerate(lines[:4]):
        if l.rstrip().endswith((":", "{", "=>", ") {")):
            sig_end = i + 1
            break
    ranges = [[1, sig_end]]
    call = [i + 1 for i, l in enumerate(lines) if next_name and re.search(rf"\b{re.escape(next_name)}\s*\(", l) and i + 1 > sig_end]
    if call:
        ranges.append([call[0], min(n, call[0] + 1)])
    else:  # the densest block in the body
        blocks, cur = [], []
        for i, l in enumerate(lines[sig_end:], sig_end + 1):
            if l.strip():
                cur.append(i)
            elif cur:
                blocks.append(cur)
                cur = []
        if cur:
            blocks.append(cur)
        if blocks:
            best = max(blocks, key=len)
            ranges.append([best[0], min(best[-1], best[0] + 4)])
    ret = [i + 1 for i, l in enumerate(lines) if re.match(r"\s*(return|yield|res\.|resolve\(|emit|print|console\.log)", l)]
    if ret and ret[-1] > ranges[-1][1]:
        ranges.append([ret[-1], ret[-1]])
    return ranges


def _symbol_phrase(label: str, kind_hint: str = "") -> str:
    if "." in label:
        parent, name = label.rsplit(".", 1)
        return f"the {name} method of {parent}"
    return f"the {label} function"


def build_tour(project: Project, prefer: list[tuple[str, str]] | None = None, max_stops: int = 3) -> list[TourStop]:
    """Follow the execution path from an entry point through the files it calls."""
    files = {f.path: f for f in project.files}
    core = [f for f in project.ranked_files() if not is_aux(f.path) and _candidates(f)]
    if not core:
        return []
    picks: list[tuple[FileInfo, object]] = []
    if prefer:
        for path, sym in prefer:
            f = files.get(path)
            if f and _candidates(f):
                s = _best_symbol(f, set(), prefer=sym.split(".")[-1].split("(")[0])
                if s and all(p[0].path != f.path or p[1].name != s.name for p in picks):
                    picks.append((f, s))
            if len(picks) >= max_stops:
                break
    imports: dict[str, list[str]] = defaultdict(list)
    for a, b in project.module_graph:
        imports[a].append(b)
    linked_flags: dict[int, bool] = {}
    if not picks:
        start = None
        for ep in project.entry_points:  # entry file, or the first file it re-exports with real code
            queue, seen = [ep], set()
            while queue and start is None:
                cur = queue.pop(0)
                if cur in seen or cur not in files or is_aux(cur):
                    continue
                seen.add(cur)
                if _candidates(files[cur]):
                    start = files[cur]
                    break
                queue.extend(imports.get(cur, []))
            if start:
                break
        start = start or core[0]
        picks.append((start, _best_symbol(start, set())))
        while len(picks) < max_stops:
            cur_f, cur_s = picks[-1]
            snippet = extract_snippet(project, cur_f, cur_s)
            idents = set(re.findall(r"[A-Za-z_]\w*", snippet.code if snippet else ""))
            file_idents = set(re.findall(r"[A-Za-z_]\w*", "\n".join(_read_lines(project, cur_f.path)))) - GENERIC_NAMES
            visited = {f.path for f, _ in picks}
            options = []
            for tgt in imports.get(cur_f.path, []):
                tf = files.get(tgt)
                if not tf or tgt in visited or not _candidates(tf) or is_aux(tgt):
                    continue
                meaningful = idents - GENERIC_NAMES
                hit = any(s.name in meaningful for s in _candidates(tf)) or \
                    any(s.name in meaningful for s in tf.symbols if s.kind in {"class", "struct"})
                file_hit = any(s.name in file_idents for s in _candidates(tf))
                options.append(((100 if hit else 40 if file_hit else 0) + tf.score, tf))
            if not options:  # broken chain: continue with the most important unvisited file
                options = [(f.score, f) for f in core if f.path not in visited]
            if not options:
                break
            best_score, nf = max(options, key=lambda o: o[0])
            linked_flags[len(picks)] = best_score >= 40 + nf.score - 1e-6 and nf.path in imports.get(cur_f.path, [])
            referenced = (idents - GENERIC_NAMES) | {x for x in file_idents if len(x) > 5}
            for cls in (s for s in nf.symbols if s.kind in {"class", "struct"} and s.name in idents):
                referenced |= {m.name for m in nf.symbols if m.parent == cls.name}
            picks.append((nf, _best_symbol(nf, referenced)))

    stops: list[TourStop] = []
    for i, (f, s) in enumerate(picks):
        snip = extract_snippet(project, f, s)
        if not snip:
            continue
        nxt = picks[i + 1][1].name if i + 1 < len(picks) else ""
        action = describe_action(s.doc) if s.doc and len(s.doc.split()) >= 3 else ""
        stops.append(TourStop(
            title=snip.symbol, file=f.path, symbol=snip.symbol, start=snip.start, end=snip.end, code=snip.code,
            language=f.language, explanation=(action[:1].upper() + action[1:] + ".") if action else "",
            focus=_focus_ranges(snip.code, nxt), linked=linked_flags.get(i, bool(prefer) and i > 0),
            context=_describe_files([f])))
    _tour_narration(project, stops)
    return stops


def _internal_calls(project: Project, st: TourStop) -> list[str]:
    kinds = {}
    for f in project.files:
        for s in f.symbols:
            if s.kind in {"function", "method", "class"} and len(s.name) > 2 and s.name not in GENERIC_NAMES:
                kinds.setdefault(s.name, s.kind)
    own = st.symbol.split(".")[-1]
    funcs, classes = [], []
    body = "\n".join(st.code.splitlines()[1:])
    for m in re.finditer(r"(?<![.\w])([A-Za-z_]\w*)\s*\(|(?:self|this)\.([A-Za-z_]\w*)\s*\(", body):
        name = m.group(1) or m.group(2)
        if name in kinds and name != own and name not in funcs + classes:
            (classes if kinds[name] == "class" else funcs).append(name)
    return (funcs + classes)[:3]


def _tour_narration(project: Project, stops: list[TourStop]) -> None:
    for i, st in enumerate(stops):
        phrase = _symbol_phrase(st.symbol)
        fname = posixpath.basename(st.file)
        action = lower_first(st.explanation.rstrip(".")) if st.explanation else ""
        if not action:
            calls = _internal_calls(project, st)
            if calls:
                action = f"calls {join_list(calls)}"
            else:
                fi = project.file(st.file)
                mod = re.split(r"[:—–(]", clean_md(fi.doc))[0].strip() if fi and fi.doc else ""
                action = f"is part of the module that {describe_action(mod)}" if mod else "does the core work"
        if i == 0:
            text = f"The implementation starts in {fname}, where {phrase} {action}."
        elif i == len(stops) - 1:
            text = f"Finally, {phrase} in {fname} {action}." if st.linked else \
                f"Finally, let's look at {phrase} in {fname}, which {action}."
        elif st.linked:
            text = f"From there, control moves to {phrase} in {fname}, which {action}."
        else:
            text = f"Next, let's look at {phrase} in {fname}, which {action}."
        if i + 1 < len(stops) and re.search(rf"\b{re.escape(stops[i + 1].symbol.split('.')[-1])}\s*\(", st.code):
            text += f" It hands off to {stops[i + 1].symbol.split('.')[-1]} next."
        st.narration = text
        if not st.explanation:
            st.explanation = action[:1].upper() + action[1:] + "."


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


def word_budget(scene_id: str, duration: float, n_tour: int = 3) -> int:
    if scene_id.startswith("tour"):
        share = SCENE_SHARE["tour"] / max(1, n_tour)
    else:
        share = SCENE_SHARE.get(scene_id, 0.08)
    return max(10, int(duration * share * WORDS_PER_SECOND))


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

    tour = build_tour(project)
    flow = heuristic_flow(project, components, tour)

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
        tour=tour,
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


def heuristic_flow(project: Project, components: list[Component], tour: list[TourStop]) -> list[str]:
    """Plain-English steps describing how control moves through the code."""
    flow: list[str] = []
    has_chain = sum(1 for c in components if c.depends_on) >= 1 and len(components) >= 2
    if len(tour) >= 2 and not has_chain:
        for st in tour:
            act = lower_first(st.explanation.rstrip(".")) or "does its part"
            flow.append(f"{st.symbol} — {act}")
        return flow
    by_name = {c.name: c for c in components}
    if components:
        first_file = tour[0].file if tour else ""
        start = next((c for c in components if first_file in c.files), None) or \
            next((c for c in components if any(p in project.entry_points for p in c.files)), None) or \
            max(components, key=lambda c: len(c.depends_on))
        order, seen, frontier = [start], {start.name}, list(start.depends_on)
        while frontier and len(order) < 5:
            nm = frontier.pop(0)
            if nm in seen or nm not in by_name:
                continue
            seen.add(nm)
            order.append(by_name[nm])
            frontier.extend(by_name[nm].depends_on)
        for c in order:
            flow.append(f"{c.name} — {describe_action(c.responsibility.rstrip('.'))}" if c.responsibility else c.name)
    return flow


def _norm_txt(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def _problem_text(n: Narrative) -> str:
    tag = _norm_txt(n.tagline)
    for cand in (n.problem, n.summary):
        c = _norm_txt(cand or "")
        if c and not (c.startswith(tag) and len(c) < len(tag) + 40):
            return cand
    feats = [lower_first(f.title.rstrip("…")) for f in n.features[:3]]
    base = n.summary or n.tagline
    return f"{base.rstrip('.')}. It gives developers {join_list(feats)}." if feats else base


def _features_text(n: Narrative) -> str:
    comp_names = {c.name for c in n.components}
    if n.features and all(f.title in comp_names or f.title == "Tested" for f in n.features):
        parts = [f"{f.title} {describe_action(f.description.rstrip('.'))}" for f in n.features[:3]
                 if f.description and not f.description.startswith("Defines ")]
        if parts:
            return "Each part has a focused job: " + "; ".join(parts) + "."
        return f"These are the parts you will work with most: {join_list([f.title for f in n.features[:4]])}."
    feats = [lower_first(f.title.rstrip("…")) for f in n.features[:4]]
    return f"Its key features are {join_list(feats)}." if feats else "Here is what it can do."


def _flow_text(flow: list[str]) -> str:
    names = [re.split(r" — |: ", f, maxsplit=1)[0].strip() for f in flow[:5]]
    if len(names) >= 2:
        first = flow[0].split(" — ", 1)
        lead = f" {names[0]} {first[1].rstrip('.')}." if len(first) == 2 else ""
        return f"Work starts in {names[0]}, then flows through {join_list(names[1:])}.{lead}"
    return sequence(flow)


def _command_action(cmd: str) -> str:
    c = cmd.strip().splitlines()[0].lower() if cmd.strip() else ""
    rules = [("git clone", "clone the repository"), ("pip install", "install the dependencies"),
             ("npm install", "install the dependencies"), ("yarn", "install the dependencies"),
             ("pnpm install", "install the dependencies"), ("poetry install", "install the dependencies"),
             ("bundle install", "install the dependencies"), ("go build", "build the project"),
             ("cargo build", "build the project"), ("mvn", "build the project"), ("gradle", "build the project"),
             ("pytest", "run the tests"), ("npm test", "run the tests"), ("go test", "run the tests"),
             ("cargo test", "run the tests"), ("npm run dev", "start the development server"),
             ("npm start", "start the app"), ("npm run start", "start the app"), ("docker", "run it with Docker"),
             ("make", "run the make targets"), ("cargo run", "run the app"), ("go run", "run the app")]
    for key, phrase in rules:
        if c.startswith(key) or f" {key}" in c:
            return phrase
    if c.startswith(("python", "node", "npx", "./")):
        return "run the app"
    return ""


SCENE_TITLES = {"intro": "", "problem": "What it is", "architecture": "Architecture", "flow": "How it works",
                "features": "Key features", "stats": "By the numbers", "quickstart": "Get started", "outro": ""}


def heuristic_scenes(project: Project, n: Narrative, duration: float) -> list[Scene]:
    langs = list(project.languages.items())
    total = sum(project.languages.values()) or 1
    main_langs = [l for l, v in langs if v / total >= 0.1][:2] or [project.primary_language]
    runtime_fw = [fw for fw in project.runtime_frameworks() if fw not in {"TypeScript", "pytest", "Jest", "Vitest", "Mocha"}]
    comps = n.components[:4]
    ids = scene_ids(len(n.tour), len(n.data_flow) >= 2)
    arch = ""
    if comps:
        arch = (f"Under the hood, the code is organized into {len(n.components)} main parts: "
                f"{join_list([c.name for c in comps])}. ")
        lead = comps[0]
        if lead.responsibility:
            arch += f"The {lead.name} module {describe_action(lead.responsibility.rstrip('.'))}."
    feats = [lower_first(f.title.rstrip("…")) for f in n.features[:4]]
    steps = n.getting_started
    qs = "Getting started takes just a few commands."
    if steps:
        actions: list[str] = []
        for st in steps:
            a_ = _command_action(st.command) or lower_first(st.title)
            if len(a_.split()) > 1 and a_ not in actions:
                actions.append(a_)
        qs = f"To get started, {join_list(actions[:4])}. The commands are shown on screen."
    texts = {
        "intro": intro_sentence(n.name, n.tagline),
        "problem": _problem_text(n),
        "architecture": arch or "Here is how the code is organized.",
        "flow": _flow_text(n.data_flow),
        "features": _features_text(n),
        "stats": (f"The repository has {len(project.source_files())} source files and {round_number(project.total_lines)} "
                  f"lines of code, mostly {join_list(main_langs)}"
                  + (f", built on {join_list(runtime_fw[:2])}" if runtime_fw else "") + "."),
        "quickstart": qs,
        "outro": f"That was {n.name}. The full documentation and slide deck were generated alongside this video.",
    }
    scenes = []
    for sid in ids:
        if sid.startswith("tour"):
            st = n.tour[int(sid[4:]) - 1]
            text, title = st.narration, f"Step {sid[4:]} · {st.symbol}"
        else:
            text, title = texts[sid], SCENE_TITLES.get(sid) or n.name
        scenes.append(Scene(sid, title, _sentence(clean_md(text), int(word_budget(sid, duration, len(n.tour)) * 1.35))))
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
            text = (root / f.path).read_text(encoding="utf-8", errors="ignore")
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
  "tour": [  // exactly 3 stops that follow the real execution path, e.g. entry point -> core logic -> the work it delegates to
    {{"file": "path from the candidate list", "symbol": "a function/method name from the candidate list",
      "explanation": "1-2 sentences on what this code does and why it matters (shown on screen)",
      "narration": "spoken walkthrough of this stop, max {tour_words} words, mention what it hands off to next"}}
  ],
  "narration": {{{narration_spec}}}
}}
Narration lines are spoken aloud by a text-to-speech voice: clear, friendly, natural English sentences, like a
senior engineer giving a demo. No markdown, no code symbols, no URLs, no file extensions read awkwardly; say
"the run function in the pipeline module" rather than "pipeline.py run()". Respect each word limit.

## Candidate functions for the tour (file: symbol, line count)
{candidates}"""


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

    spec = ", ".join(f'"{sid}": "max {word_budget(sid, duration)} words"'
                     for sid in scene_ids(0, True))
    cands = []
    for f in [f for f in project.ranked_files() if not is_aux(f.path)][:30]:
        for sym in _candidates(f)[:8]:
            label = f"{sym.parent}.{sym.name}" if sym.parent else sym.name
            cands.append(f"- {f.path}: {label} ({sym.end_line - sym.line + 1} lines)")
    summ_txt = "\n".join(f"- {p}: {i.get('summary', '')} (symbols: {', '.join(i.get('key_symbols', [])[:6])})"
                         for p, i in summaries.items())
    say("Synthesizing the project story")
    try:
        data = llm.complete_json(SYSTEM, REDUCE_PROMPT.format(
            name=project.name, duration=duration, digest=project_digest(project),
            summaries=summ_txt or "(none)", narration_spec=spec, candidates="\n".join(cands[:150]) or "(none)",
            tour_words=word_budget("tour1", duration)), max_tokens=8000)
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
    tour_spec = [t for t in d.get("tour") or [] if isinstance(t, dict) and t.get("file") in known]
    if tour_spec:
        stops = build_tour(project, prefer=[(t["file"], _str(t.get("symbol"))) for t in tour_spec])
        by_file = {t["file"]: t for t in tour_spec}
        for st in stops:
            spec_ = by_file.get(st.file, {})
            st.explanation = _str(spec_.get("explanation"), st.explanation)
            st.narration = _str(spec_.get("narration"), st.narration)
        if stops:
            n.tour = stops
    n.scenes = heuristic_scenes(project, n, duration)
    narration = d.get("narration") or {}
    for s in n.scenes:
        t = _str(narration.get(s.id)) if isinstance(narration, dict) else ""
        if t:
            s.narration = _sentence(clean_md(t), int(word_budget(s.id, duration, len(n.tour)) * 1.3))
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
