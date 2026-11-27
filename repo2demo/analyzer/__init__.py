"""Static analysis of a source tree into a :class:`Project` model."""
from __future__ import annotations

import math
import posixpath
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from .generic import analyze_generic
from .manifests import detect_ci, detect_frameworks, parse_manifests
from .model import FileInfo, GitInfo, Project, Symbol
from .python_ast import analyze_python
from .scanner import CONFIG_NAMES, count_lines, iter_files

__all__ = ["analyze", "Project", "FileInfo", "Symbol"]

TEST_RE = re.compile(
    r"(^|/)(tests?|__tests__|spec|specs|testing|e2e)(/|$)|(^|/)test_[^/]+\.py$|_test\.(py|go)$|"
    r"\.(test|spec)\.[jt]sx?$|Tests?\.(java|kt|cs)$|_spec\.rb$|\.robot$"
)
ENTRY_NAMES = {
    "main.py", "__main__.py", "app.py", "manage.py", "wsgi.py", "asgi.py", "server.py", "cli.py",
    "main.go", "main.rs", "lib.rs", "index.js", "index.ts", "index.tsx", "main.js", "main.ts",
    "main.tsx", "app.js", "app.ts", "server.js", "server.ts", "App.tsx", "App.jsx", "App.vue",
    "Program.cs", "main.c", "main.cpp", "main.kt", "main.dart", "index.php", "config.ru",
}
AUX_DIRS = {"example", "examples", "sample", "samples", "demo", "demos", "docs", "doc", "benchmark",
            "benchmarks", "bench", "fixtures", "playground", "website", "site", "contrib"}
CORE_HINTS = ("core", "engine", "service", "api", "server", "app", "main", "cli", "pipeline",
              "router", "handler", "controller", "model", "manager", "client")
README_NAMES = ("README.md", "README.rst", "README.txt", "README", "readme.md", "Readme.md")


def _git(root: Path, *args: str) -> str:
    try:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def is_aux(path: str) -> bool:
    """Examples, docs, benchmarks… — real code, but not the product itself."""
    return any(part.lower() in AUX_DIRS for part in path.split("/")[:-1])


def git_info(root: Path) -> GitInfo:
    if not (root / ".git").exists():
        return GitInfo()
    commits = _git(root, "rev-list", "--count", "HEAD")
    authors = _git(root, "log", "--format=%ae")
    return GitInfo(
        remote=_git(root, "config", "--get", "remote.origin.url"),
        branch=_git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        commits=int(commits) if commits.isdigit() else 0,
        contributors=len(set(authors.splitlines())) if authors else 0,
        last_commit=_git(root, "log", "-1", "--format=%cs"),
        first_commit=(_git(root, "log", "--reverse", "--format=%cs").splitlines() or [""])[0],
        shallow=(root / ".git" / "shallow").exists(),
    )


def _read_readme(root: Path) -> str:
    for n in README_NAMES:
        p = root / n
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="ignore")[:60_000]
    return ""


def _license(root: Path, declared: str) -> str:
    if declared:
        return declared
    for n in ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING"):
        p = root / n
        if p.is_file():
            head = p.read_text(encoding="utf-8", errors="ignore")[:600].lower()
            for key, name in (("mit license", "MIT"), ("apache license", "Apache-2.0"),
                              ("gnu general public license", "GPL"), ("bsd", "BSD"),
                              ("mozilla public", "MPL-2.0"), ("unlicense", "Unlicense"),
                              ("gnu lesser", "LGPL")):
                if key in head:
                    return name
            return "Custom"
    return ""


def _description_from_readme(readme: str) -> str:
    """First real paragraph of the README (skipping headings, badges, html)."""
    para: list[str] = []
    for line in readme.splitlines():
        s = line.strip()
        if not s:
            if para:
                break
            continue
        if s.startswith(("#", "![", "[![", "<", "---", "===", "|", "```", "> [!")) or re.fullmatch(r"[=\-]+", s):
            if para:
                break
            continue
        para.append(s.lstrip("> "))
    text = " ".join(para)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*_`]", "", text)
    return text.strip()[:500]


class _Resolver:
    """Resolve import strings to files inside the project."""

    def __init__(self, files: list[FileInfo], go_module: str = ""):
        self.paths = {f.path for f in files}
        self.go_module = go_module
        self.py_modules: dict[str, str] = {}
        self.by_basename: dict[str, list[str]] = defaultdict(list)
        self.dirs: dict[str, list[str]] = defaultdict(list)
        for f in files:
            self.by_basename[posixpath.basename(f.path)].append(f.path)
            self.dirs[f.directory].append(f.path)
            if f.language == "Python":
                mod = f.path[:-3] if f.path.endswith(".py") else f.path
                if mod.endswith("/__init__"):
                    mod = mod[: -len("/__init__")]
                parts = mod.split("/")
                for i in range(len(parts)):  # allow src/ layouts etc.
                    self.py_modules.setdefault(".".join(parts[i:]), f.path)

    def resolve(self, f: FileInfo, imp: str) -> str | None:
        lang = f.language
        if lang == "Python":
            if imp.startswith("."):
                level = len(imp) - len(imp.lstrip("."))
                base = f.directory.split("/") if f.directory != "." else []
                base = base[: len(base) - (level - 1)] if level > 1 else base
                rest = imp.lstrip(".")
                imp = ".".join([*base, *(rest.split(".") if rest else [])])
            parts = imp.split(".")
            for i in range(len(parts), 0, -1):
                hit = self.py_modules.get(".".join(parts[:i]))
                if hit:
                    return hit
            return None
        if lang in {"JavaScript", "TypeScript", "Vue", "Svelte"}:
            if imp.startswith((".", "/")):
                base = posixpath.normpath(posixpath.join(f.directory, imp))
            elif imp.startswith(("@/", "~/")):
                base = "src/" + imp[2:]
            else:
                return None
            for cand in (base, *(base + e for e in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".vue", ".svelte")),
                         *(base + "/index" + e for e in (".ts", ".tsx", ".js", ".jsx"))):
                if cand in self.paths:
                    return cand
            return None
        if lang == "Go":
            if self.go_module and imp.startswith(self.go_module):
                d = imp[len(self.go_module):].strip("/") or "."
                cands = [p for p in self.dirs.get(d, []) if not p.endswith("_test.go")]
                return cands[0] if cands else None
            return None
        if lang == "Rust":
            name = imp.replace("crate::", "").replace("super::", "").split("::")[0]
            for cand in (f"{f.directory}/{name}.rs", f"{f.directory}/{name}/mod.rs", f"src/{name}.rs", f"src/{name}/mod.rs"):
                if cand.lstrip("./") in self.paths:
                    return cand.lstrip("./")
            return None
        if lang in {"Java", "Kotlin", "Scala"}:
            tail = imp.replace(".", "/")
            for p in self.paths:
                if p.endswith(tail + ".java") or p.endswith(tail + ".kt") or p.endswith(tail + ".scala"):
                    return p
            return None
        if lang in {"C", "C++", "Objective-C"}:
            cands = self.by_basename.get(posixpath.basename(imp), [])
            return cands[0] if cands else None
        if lang == "Ruby":
            base = posixpath.normpath(posixpath.join(f.directory, imp))
            for cand in (base + ".rb", "lib/" + imp + ".rb"):
                if cand in self.paths:
                    return cand
        return None


def analyze(root: str | Path, source: str | None = None, max_files: int = 5000) -> Project:
    root = Path(root).resolve()
    manifest = parse_manifests(root)
    readme = _read_readme(root)
    name = manifest.get("name") or root.name
    project = Project(name=name.split("/")[-1], root=str(root), source=source or str(root))

    files: list[FileInfo] = []
    gen = iter_files(root, max_files=max_files)
    for path, rel, lang in gen:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        lines, code = count_lines(text, lang)
        fi = FileInfo(path=rel, language=lang, lines=lines, code_lines=code, size=len(text))
        fi.is_test = bool(TEST_RE.search(rel))
        fi.is_config = path.name in CONFIG_NAMES or lang in {"JSON", "YAML", "TOML", "INI", "XML"}
        if lang == "Python":
            syms, imps, doc, has_main = analyze_python(text, rel)
            fi.symbols, fi.imports, fi.doc = syms, imps, doc
            fi.is_entry = has_main or path.name in ENTRY_NAMES
        else:
            syms, imps, doc = analyze_generic(text, rel, lang)
            fi.symbols, fi.imports, fi.doc = syms, imps, doc
            fi.is_entry = (path.name in ENTRY_NAMES and (not path.name.startswith("index.") or rel.count("/") <= 1)) \
                or bool(re.match(r"cmd/[^/]+/main\.go$", rel))
            if lang == "Java" and re.search(r"public\s+static\s+void\s+main\s*\(", text):
                fi.is_entry = True
            if lang == "Go" and "package main" in text and "func main()" in text:
                fi.is_entry = True
        files.append(fi)
    project.skipped_files = getattr(iter_files, "last_skipped", 0)

    by_path = {f.path: f for f in files}
    declared: list[str] = []
    for ep in manifest.get("entry_points", []):
        for cand in (ep, ep + ".js", ep + ".ts", ep + "/index.js", ep + "/index.ts"):
            if cand in by_path:
                by_path[cand].is_entry = True
                if cand not in declared:
                    declared.append(cand)
                break

    project.files = files
    lang_counter: Counter[str] = Counter()
    dir_counter: Counter[str] = Counter()
    for f in project.source_files():
        lang_counter[f.language] += f.code_lines
        top = f.path.split("/", 1)[0] if "/" in f.path else "(root)"
        dir_counter[top] += f.code_lines
    project.languages = dict(lang_counter.most_common())
    project.directories = dict(dir_counter.most_common())

    # --- module graph ----------------------------------------------------------
    resolver = _Resolver(files, manifest.get("go_module", ""))
    edges: set[tuple[str, str]] = set()
    for f in files:
        for imp in f.imports:
            tgt = resolver.resolve(f, imp)
            if tgt and tgt != f.path:
                edges.add((f.path, tgt))
    project.module_graph = sorted(edges)
    in_deg = Counter(t for _, t in edges)

    # --- importance score ------------------------------------------------------
    for f in files:
        if f.is_config or f.language in {"Markdown", "Text", "JSON", "YAML", "TOML", "CSV", "XML", "INI"}:
            f.score = 0.0
            continue
        depth = f.path.count("/")
        base = posixpath.basename(f.path).lower()
        s = math.log1p(f.code_lines) + 2.5 * math.log1p(in_deg.get(f.path, 0))
        s += 0.15 * min(len(f.symbols), 30)
        s += 4.0 if f.is_entry else 0.0
        s += 1.0 if any(h in base for h in CORE_HINTS) else 0.0
        s += 0.5 if f.doc else 0.0
        s -= 0.35 * depth
        s -= 3.0 if f.is_test else 0.0
        s -= 3.0 if is_aux(f.path) else 0.0
        s -= 2.0 if base in {"__init__.py", "setup.py", "conftest.py"} and f.code_lines < 30 else 0.0
        s -= 2.0 if f.language in {"CSS", "SCSS", "HTML"} else 0.0
        f.score = round(s, 3)

    others = [f.path for f in sorted(files, key=lambda x: -x.score)
              if f.is_entry and f.path not in declared and not f.is_test and not is_aux(f.path)]
    project.entry_points = (declared + others)[:8]
    project.dependencies = manifest["deps"]
    project.dev_dependencies = manifest["dev_deps"]
    project.frameworks = detect_frameworks(manifest["deps"], manifest["dev_deps"])
    project.scripts = manifest["scripts"]
    project.readme = readme
    project.description = manifest.get("description") or _description_from_readme(readme)
    project.license = _license(root, manifest.get("license", ""))
    project.has_tests = any(f.is_test for f in files)
    project.has_docker = any(Path(f.path).name.startswith(("Dockerfile", "docker-compose")) for f in files) \
        or (root / "Dockerfile").exists()
    project.ci_systems = detect_ci(root)
    project.has_ci = bool(project.ci_systems)
    project.git = git_info(root)
    return project
