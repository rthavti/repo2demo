"""Walk a source tree, classify files and count lines."""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path

LANGUAGES: dict[str, str] = {
    ".py": "Python", ".pyi": "Python",
    ".js": "JavaScript", ".mjs": "JavaScript", ".cjs": "JavaScript", ".jsx": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript", ".mts": "TypeScript",
    ".go": "Go", ".rs": "Rust", ".java": "Java", ".kt": "Kotlin", ".kts": "Kotlin",
    ".scala": "Scala", ".cs": "C#", ".fs": "F#", ".swift": "Swift", ".m": "Objective-C",
    ".c": "C", ".h": "C", ".cc": "C++", ".cpp": "C++", ".cxx": "C++", ".hpp": "C++", ".hh": "C++",
    ".rb": "Ruby", ".php": "PHP", ".lua": "Lua", ".dart": "Dart", ".ex": "Elixir", ".exs": "Elixir",
    ".erl": "Erlang", ".hs": "Haskell", ".clj": "Clojure", ".r": "R", ".jl": "Julia",
    ".sh": "Shell", ".bash": "Shell", ".zsh": "Shell", ".ps1": "PowerShell",
    ".vue": "Vue", ".svelte": "Svelte", ".html": "HTML", ".htm": "HTML",
    ".css": "CSS", ".scss": "SCSS", ".sass": "SCSS", ".less": "CSS",
    ".sql": "SQL", ".proto": "Protobuf", ".graphql": "GraphQL", ".gql": "GraphQL",
    ".tf": "Terraform", ".hcl": "Terraform", ".groovy": "Groovy", ".gradle": "Groovy",
    ".robot": "Robot Framework", ".cmake": "CMake", ".zig": "Zig", ".nim": "Nim",
    ".md": "Markdown", ".mdx": "Markdown", ".rst": "reStructuredText", ".txt": "Text",
    ".json": "JSON", ".yaml": "YAML", ".yml": "YAML", ".toml": "TOML", ".xml": "XML",
    ".ini": "INI", ".cfg": "INI", ".csv": "CSV",
}

SPECIAL_FILES = {
    "Dockerfile": "Docker", "Makefile": "Make", "CMakeLists.txt": "CMake",
    "Jenkinsfile": "Groovy", "Rakefile": "Ruby", "Gemfile": "Ruby", "Vagrantfile": "Ruby",
}

CONFIG_NAMES = {
    "package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "tsconfig.json",
    "pyproject.toml", "setup.cfg", "requirements.txt", "poetry.lock", "Pipfile", "Pipfile.lock",
    "go.mod", "go.sum", "Cargo.toml", "Cargo.lock", "pom.xml", "build.gradle", "settings.gradle",
    "composer.json", "composer.lock", "Gemfile", "Gemfile.lock", ".eslintrc", ".prettierrc",
    "Dockerfile", "docker-compose.yml", "docker-compose.yaml", "Makefile", "mkdocs.yml",
}

IGNORED_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "bower_components", "vendor", "third_party",
    "venv", ".venv", "env", ".env", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    ".tox", ".nox", "dist", "build", "out", "target", "bin", "obj", ".next", ".nuxt", ".svelte-kit",
    ".idea", ".vscode", "coverage", ".coverage", "htmlcov", ".gradle", ".terraform", ".cache",
    "site-packages", "Pods", "DerivedData", ".dart_tool", ".expo", "storybook-static",
    "repo2demo-output",
}

IGNORED_SUFFIXES = (
    ".min.js", ".min.css", ".map", ".lock", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico",
    ".webp", ".pdf", ".zip", ".gz", ".tar", ".tgz", ".7z", ".jar", ".war", ".class", ".so", ".dll",
    ".dylib", ".exe", ".o", ".a", ".pyc", ".woff", ".woff2", ".ttf", ".otf", ".eot", ".mp4",
    ".mp3", ".wav", ".mov", ".bin", ".pkl", ".pt", ".onnx", ".h5", ".parquet", ".db", ".sqlite",
)

COMMENT_PREFIXES = {
    "Python": ("#",), "Shell": ("#",), "Ruby": ("#",), "R": ("#",), "YAML": ("#",), "TOML": ("#",),
    "Elixir": ("#",), "Julia": ("#",), "PowerShell": ("#",), "Terraform": ("#", "//"),
    "Docker": ("#",), "Make": ("#",), "CMake": ("#",), "Robot Framework": ("#",),
    "SQL": ("--",), "Lua": ("--",), "Haskell": ("--",), "Erlang": ("%",), "Clojure": (";",),
}
DEFAULT_COMMENT = ("//", "/*", "*", "*/")

MAX_FILE_BYTES = 1_000_000


def language_for(path: Path) -> str | None:
    if path.name in SPECIAL_FILES:
        return SPECIAL_FILES[path.name]
    if path.name.startswith("Dockerfile"):
        return "Docker"
    return LANGUAGES.get(path.suffix.lower())


def _load_gitignore(root: Path) -> list[str]:
    gi = root / ".gitignore"
    if not gi.is_file():
        return []
    patterns = []
    for raw in gi.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        patterns.append(line.rstrip("/"))
    return patterns


def _ignored(rel: str, name: str, patterns: list[str]) -> bool:
    for p in patterns:
        p2 = p.lstrip("/")
        if fnmatch.fnmatch(name, p2) or fnmatch.fnmatch(rel, p2) or fnmatch.fnmatch(rel, p2 + "/*"):
            return True
        if "/" not in p2 and fnmatch.fnmatch(rel, "*/" + p2):
            return True
    return False


def is_binary(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            chunk = fh.read(4096)
        return b"\x00" in chunk
    except OSError:
        return True


def count_lines(text: str, language: str) -> tuple[int, int]:
    lines = text.splitlines()
    prefixes = COMMENT_PREFIXES.get(language, DEFAULT_COMMENT)
    code = 0
    for ln in lines:
        s = ln.strip()
        if s and not s.startswith(prefixes):
            code += 1
    return len(lines), code


def iter_files(root: Path, max_files: int = 5000):
    """Yield (path, rel, language) for every text file worth analyzing."""
    patterns = _load_gitignore(root)
    count = 0
    skipped = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        rel_dir = dp.relative_to(root).as_posix()
        rel_dir = "" if rel_dir == "." else rel_dir
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in IGNORED_DIRS
            and not d.endswith(".egg-info")
            and not (d.startswith(".") and d not in {".github", ".gitlab", ".circleci"})
            and not _ignored(f"{rel_dir}/{d}".lstrip("/"), d, patterns)
        )
        for name in sorted(filenames):
            p = dp / name
            rel = f"{rel_dir}/{name}".lstrip("/")
            if name.lower().endswith(IGNORED_SUFFIXES) or _ignored(rel, name, patterns):
                continue
            lang = language_for(p)
            if lang is None:
                continue
            try:
                if p.is_symlink() or p.stat().st_size > MAX_FILE_BYTES or is_binary(p):
                    skipped += 1
                    continue
            except OSError:
                continue
            count += 1
            if count > max_files:
                skipped += 1
                continue
            yield p, rel, lang
    iter_files.last_skipped = skipped  # type: ignore[attr-defined]
