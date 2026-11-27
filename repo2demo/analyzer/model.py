"""Data model describing an analyzed project."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Symbol:
    name: str
    kind: str  # class | function | method | interface | struct | enum | trait | type
    file: str
    line: int
    end_line: int | None = None
    signature: str = ""
    doc: str = ""
    parent: str | None = None
    exported: bool = True


@dataclass
class FileInfo:
    path: str  # relative, posix separators
    language: str
    lines: int
    code_lines: int
    size: int
    symbols: list[Symbol] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    doc: str = ""  # module-level docstring / header comment
    is_test: bool = False
    is_entry: bool = False
    is_config: bool = False
    score: float = 0.0  # importance ranking

    @property
    def directory(self) -> str:
        return self.path.rsplit("/", 1)[0] if "/" in self.path else "."


@dataclass
class GitInfo:
    remote: str = ""
    branch: str = ""
    commits: int = 0
    contributors: int = 0
    last_commit: str = ""
    first_commit: str = ""
    shallow: bool = False


@dataclass
class Project:
    name: str
    root: str
    source: str
    description: str = ""
    files: list[FileInfo] = field(default_factory=list)
    languages: dict[str, int] = field(default_factory=dict)  # language -> code lines
    dependencies: dict[str, list[str]] = field(default_factory=dict)  # ecosystem -> names
    dev_dependencies: dict[str, list[str]] = field(default_factory=dict)
    frameworks: list[str] = field(default_factory=list)
    scripts: dict[str, str] = field(default_factory=dict)
    entry_points: list[str] = field(default_factory=list)
    readme: str = ""
    license: str = ""
    has_tests: bool = False
    has_docker: bool = False
    has_ci: bool = False
    ci_systems: list[str] = field(default_factory=list)
    git: GitInfo = field(default_factory=GitInfo)
    module_graph: list[tuple[str, str]] = field(default_factory=list)  # (from_file, to_file)
    directories: dict[str, int] = field(default_factory=dict)  # top-level dir -> code lines
    skipped_files: int = 0

    # ---- convenience -------------------------------------------------
    @property
    def total_lines(self) -> int:
        return sum(f.code_lines for f in self.files)

    @property
    def primary_language(self) -> str:
        if not self.languages:
            return "Unknown"
        return max(self.languages.items(), key=lambda kv: kv[1])[0]

    @property
    def symbol_count(self) -> int:
        return sum(len(f.symbols) for f in self.files)

    def runtime_frameworks(self) -> list[str]:
        """Frameworks coming from runtime (not dev/test-only) dependencies."""
        from .manifests import detect_frameworks
        return detect_frameworks(self.dependencies, {})

    def source_files(self) -> list[FileInfo]:
        return [f for f in self.files if not f.is_config and f.language not in NON_CODE_LANGUAGES]

    def ranked_files(self, include_tests: bool = False) -> list[FileInfo]:
        files = [f for f in self.source_files() if include_tests or not f.is_test]
        return sorted(files, key=lambda f: f.score, reverse=True)

    def file(self, path: str) -> FileInfo | None:
        for f in self.files:
            if f.path == path:
                return f
        return None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_lines"] = self.total_lines
        d["primary_language"] = self.primary_language
        d["symbol_count"] = self.symbol_count
        return d


NON_CODE_LANGUAGES = {"Markdown", "JSON", "YAML", "TOML", "Text", "XML", "INI", "reStructuredText", "CSV"}
