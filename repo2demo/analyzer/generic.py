"""Regex-based symbol and import extraction for non-Python languages.

This is deliberately heuristic: it trades precision for zero dependencies and
broad language coverage. It finds top-level declarations well enough to build
an API index, an architecture view and to pick code snippets for the video.
"""
from __future__ import annotations

import re

from .model import Symbol

_JS_KEYWORDS = {"if", "for", "while", "switch", "catch", "return", "function", "constructor", "else"}

PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "JavaScript": [
        ("class", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)(.*)")),
        ("function", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*(\([^)]*\)?)")),
        ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=>")),
        ("method", re.compile(r"^\s{2,}(?:public\s+|private\s+|protected\s+|static\s+|async\s+|readonly\s+)*([A-Za-z_$][\w$]*)\s*(\([^)]*\))\s*(?::\s*[^{]+)?\{\s*$")),
    ],
    "Go": [
        ("function", re.compile(r"^func\s+(?:\(([^)]*)\)\s*)?([A-Za-z_]\w*)\s*(\([^)]*\)?.*?)\{?\s*$")),
        ("struct", re.compile(r"^type\s+([A-Za-z_]\w*)\s+struct\b")),
        ("interface", re.compile(r"^type\s+([A-Za-z_]\w*)\s+interface\b")),
        ("type", re.compile(r"^type\s+([A-Za-z_]\w*)\s+(?!struct|interface)\w")),
    ],
    "Rust": [
        ("function", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_]\w*)\s*(<[^>]*>)?\s*(\([^)]*\)?.*)")),
        ("struct", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_]\w*)")),
        ("enum", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?enum\s+([A-Za-z_]\w*)")),
        ("trait", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?trait\s+([A-Za-z_]\w*)")),
    ],
    "Java": [
        ("class", re.compile(r"^\s*(?:public\s+|protected\s+|private\s+|abstract\s+|final\s+|static\s+|sealed\s+)*(class|interface|enum|record)\s+([A-Za-z_]\w*)")),
        ("method", re.compile(r"^\s+(?:@\w+\s+)*(?:public|protected|private)\s+(?:static\s+|final\s+|abstract\s+|synchronized\s+|default\s+)*[\w<>\[\],.?\s]+?\s+([a-zA-Z_]\w*)\s*(\([^)]*\)?)")),
    ],
    "C#": [
        ("class", re.compile(r"^\s*(?:public\s+|internal\s+|protected\s+|private\s+|abstract\s+|sealed\s+|static\s+|partial\s+)*(class|interface|enum|struct|record)\s+([A-Za-z_]\w*)")),
        ("method", re.compile(r"^\s+(?:public|protected|private|internal)\s+(?:static\s+|virtual\s+|override\s+|async\s+|abstract\s+)*[\w<>\[\],.?\s]+?\s+([A-Za-z_]\w*)\s*(\([^)]*\)?)")),
    ],
    "Kotlin": [
        ("class", re.compile(r"^\s*(?:data\s+|sealed\s+|abstract\s+|open\s+|enum\s+|private\s+|internal\s+)*(class|interface|object)\s+([A-Za-z_]\w*)")),
        ("function", re.compile(r"^\s*(?:override\s+|private\s+|internal\s+|suspend\s+|inline\s+|public\s+)*fun\s+(?:<[^>]+>\s*)?(?:[\w.]+\.)?([A-Za-z_]\w*)\s*(\([^)]*\)?)")),
    ],
    "Swift": [
        ("class", re.compile(r"^\s*(?:public\s+|open\s+|final\s+|private\s+|internal\s+)*(class|struct|protocol|enum|actor)\s+([A-Za-z_]\w*)")),
        ("function", re.compile(r"^\s*(?:public\s+|open\s+|private\s+|internal\s+|static\s+|override\s+|@\w+\s+)*func\s+([A-Za-z_]\w*)\s*(\([^)]*\)?)")),
    ],
    "C": [
        ("function", re.compile(r"^(?!\s)(?!.*\b(?:if|while|for|switch|return|else)\b)[\w\*\s]+?\b([A-Za-z_]\w*)\s*(\([^;{]*\))\s*\{?\s*$")),
        ("struct", re.compile(r"^\s*(?:typedef\s+)?struct\s+([A-Za-z_]\w*)\s*\{")),
    ],
    "C++": [
        ("class", re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?(class|struct)\s+([A-Za-z_]\w*)\s*(?:final\s*)?(?::[^{]*)?\{?\s*$")),
        ("function", re.compile(r"^(?!\s)(?!.*\b(?:if|while|for|switch|return|else)\b)[\w\*&:<>,\s]+?\b([A-Za-z_~][\w:]*)\s*(\([^;{]*\))\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?\{?\s*$")),
    ],
    "Ruby": [
        ("class", re.compile(r"^\s*(class|module)\s+([A-Z]\w*(?:::\w+)*)")),
        ("method", re.compile(r"^\s*def\s+(self\.)?([a-zA-Z_]\w*[?!=]?)\s*(\(.*\))?")),
    ],
    "PHP": [
        ("class", re.compile(r"^\s*(?:abstract\s+|final\s+)?(class|interface|trait|enum)\s+([A-Za-z_]\w*)")),
        ("function", re.compile(r"^\s*(?:public\s+|protected\s+|private\s+|static\s+)*function\s+([A-Za-z_]\w*)\s*(\([^)]*\)?)")),
    ],
    "Dart": [
        ("class", re.compile(r"^\s*(?:abstract\s+)?(class|mixin|enum|extension)\s+([A-Za-z_]\w*)")),
    ],
    "Elixir": [
        ("class", re.compile(r"^\s*(defmodule)\s+([A-Z][\w.]*)")),
        ("function", re.compile(r"^\s*def\s+([a-z_]\w*[?!]?)\s*(\(.*\))?")),
    ],
    "Shell": [
        ("function", re.compile(r"^\s*(?:function\s+)?([A-Za-z_][\w-]*)\s*\(\)\s*\{?")),
    ],
    "Robot Framework": [
        ("function", re.compile(r"^([A-Z][^\t#]{2,}?)\s*$")),
    ],
}
PATTERNS["TypeScript"] = PATTERNS["JavaScript"] + [
    ("interface", re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_$][\w$]*)")),
    ("type", re.compile(r"^\s*(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*=")),
    ("enum", re.compile(r"^\s*(?:export\s+)?(?:const\s+)?enum\s+([A-Za-z_$][\w$]*)")),
]
PATTERNS["Vue"] = PATTERNS["JavaScript"]
PATTERNS["Svelte"] = PATTERNS["JavaScript"]
PATTERNS["Scala"] = PATTERNS["Kotlin"]
PATTERNS["Objective-C"] = PATTERNS["C"]

IMPORT_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "JavaScript": [
        re.compile(r"""^\s*import\s+(?:[^'"]*?\s+from\s+)?['"]([^'"]+)['"]"""),
        re.compile(r"""require\(\s*['"]([^'"]+)['"]\s*\)"""),
        re.compile(r"""^\s*export\s+(?:\*|\{[^}]*\})\s+from\s+['"]([^'"]+)['"]"""),
    ],
    "Go": [re.compile(r'^\s*(?:import\s+)?(?:\w+\s+)?"([^"]+)"\s*$')],
    "Rust": [re.compile(r"^\s*(?:pub\s+)?use\s+([\w:]+)"), re.compile(r"^\s*(?:pub\s+)?mod\s+(\w+)\s*;")],
    "Java": [re.compile(r"^\s*import\s+(?:static\s+)?([\w.]+)")],
    "Kotlin": [re.compile(r"^\s*import\s+([\w.]+)")],
    "C#": [re.compile(r"^\s*using\s+([\w.]+)\s*;")],
    "C": [re.compile(r'^\s*#\s*include\s+[<"]([^>"]+)[>"]')],
    "Ruby": [re.compile(r"""^\s*require(?:_relative)?\s+['"]([^'"]+)['"]""")],
    "PHP": [re.compile(r"^\s*use\s+([\w\\]+)")],
    "Swift": [re.compile(r"^\s*import\s+(\w+)")],
    "Dart": [re.compile(r"""^\s*import\s+['"]([^'"]+)['"]""")],
}
IMPORT_PATTERNS["TypeScript"] = IMPORT_PATTERNS["JavaScript"]
IMPORT_PATTERNS["Vue"] = IMPORT_PATTERNS["JavaScript"]
IMPORT_PATTERNS["Svelte"] = IMPORT_PATTERNS["JavaScript"]
IMPORT_PATTERNS["C++"] = IMPORT_PATTERNS["C"]
IMPORT_PATTERNS["Objective-C"] = IMPORT_PATTERNS["C"]
IMPORT_PATTERNS["Scala"] = IMPORT_PATTERNS["Kotlin"]

BRACE_LANGS = {"JavaScript", "TypeScript", "Go", "Rust", "Java", "C#", "Kotlin", "Swift", "C", "C++",
               "PHP", "Dart", "Scala", "Vue", "Svelte", "Objective-C"}

_COMMENT_RE = re.compile(r"^\s*(?://+|/\*+|\*+/?|#+(?!include|define|!)|--)\s?(.*?)\s*(?:\*/)?\s*$")


def _doc_above(lines: list[str], idx: int) -> str:
    """Collect the comment block immediately above line ``idx`` (0-based)."""
    collected: list[str] = []
    j = idx - 1
    while j >= 0 and len(collected) < 12:
        s = lines[j].strip()
        if not s:
            if collected:
                break
            j -= 1
            continue
        if s.startswith("@"):  # decorators / annotations
            j -= 1
            continue
        m = _COMMENT_RE.match(lines[j])
        if not m:
            break
        txt = m.group(1).strip()
        if txt and not txt.startswith("@") and txt not in {"*", "/"}:
            collected.append(txt)
        j -= 1
    collected.reverse()
    if not collected:
        return ""
    text = ""
    for part in collected[:4]:
        text = (text + " " + part).strip()
        if text.endswith((".", "!", "?")):
            break
    return text


def _block_end(lines: list[str], idx: int, language: str) -> int | None:
    if language in BRACE_LANGS:
        depth = 0
        seen = False
        for j in range(idx, min(len(lines), idx + 400)):
            line = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//.*$', "", lines[j])
            opens, closes = line.count("{"), line.count("}")
            if opens:
                seen = True
            depth += opens - closes
            if seen and depth <= 0:
                return j + 1
            if not seen and j > idx + 3:
                return None
        return None
    if language in {"Ruby", "Elixir"}:
        indent = len(lines[idx]) - len(lines[idx].lstrip())
        for j in range(idx + 1, min(len(lines), idx + 400)):
            s = lines[j]
            if s.strip() == "end" and len(s) - len(s.lstrip()) == indent:
                return j + 1
    return None


def analyze_generic(text: str, rel: str, language: str) -> tuple[list[Symbol], list[str], str]:
    lines = text.splitlines()
    symbols: list[Symbol] = []
    imports: list[str] = []
    pats = PATTERNS.get(language, [])
    ipats = IMPORT_PATTERNS.get(language, [])
    in_go_import_block = False
    current_class: str | None = None
    class_indent = -1

    for i, line in enumerate(lines):
        if len(line) > 400:
            continue
        stripped = line.strip()
        if language == "Go":
            if stripped.startswith("import ("):
                in_go_import_block = True
                continue
            if in_go_import_block:
                if stripped.startswith(")"):
                    in_go_import_block = False
                    continue
                m = re.match(r'^(?:\w+\s+)?"([^"]+)"', stripped)
                if m:
                    imports.append(m.group(1))
                continue
        for ip in ipats:
            m = ip.search(line)
            if m:
                imports.append(m.group(1))
                break

        indent = len(line) - len(line.lstrip())
        if current_class and indent <= class_indent and stripped and not stripped.startswith(("}", ")")):
            current_class = None

        for kind, pat in pats:
            m = pat.match(line)
            if not m:
                continue
            groups = [g for g in m.groups()]
            if language == "Go" and kind == "function":
                receiver, name, rest = groups[0], groups[1], groups[2] or ""
                sig = f"func {'(' + receiver + ') ' if receiver else ''}{name}{rest}".rstrip(" {")
                parent = receiver.split()[-1].lstrip("*") if receiver else None
                symbols.append(Symbol(name, "method" if receiver else "function", rel, i + 1,
                                      _block_end(lines, i, language), sig, _doc_above(lines, i),
                                      parent, name[:1].isupper()))
                break
            if kind == "class" and len(groups) >= 2 and groups[0] in {
                "class", "interface", "enum", "record", "struct", "module", "trait", "object",
                "protocol", "actor", "mixin", "extension", "defmodule"}:
                k, name = groups[0], groups[1]
                kind_name = {"module": "class", "defmodule": "class", "object": "class", "record": "class",
                             "protocol": "interface", "actor": "class", "mixin": "class",
                             "extension": "class"}.get(k, k)
                sig = stripped.rstrip("{ ").strip()
            else:
                name = groups[0] if kind != "method" or language != "Ruby" else groups[1]
                if language == "Ruby" and kind == "method":
                    name = groups[1]
                kind_name = kind
                sig = stripped.rstrip("{ ").strip()
            if not name or name in _JS_KEYWORDS:
                continue
            if kind_name == "method" and language in {"JavaScript", "TypeScript"} and not current_class:
                continue
            parent = current_class if kind_name in {"method", "function"} and current_class else None
            if parent and kind_name == "function":
                kind_name = "method"
            sym = Symbol(name=name, kind=kind_name, file=rel, line=i + 1,
                         end_line=_block_end(lines, i, language), signature=sig[:200],
                         doc=_doc_above(lines, i), parent=parent,
                         exported=not name.startswith("_"))
            symbols.append(sym)
            if kind_name in {"class", "struct", "interface", "trait", "enum"}:
                current_class = name
                class_indent = indent
            break

    header = ""
    for i, line in enumerate(lines[:30]):
        if line.strip() and not _COMMENT_RE.match(line):
            if i:
                header = _doc_above(lines, i)
            break
    if language == "Robot Framework":
        symbols = _robot_keywords(lines, rel)
    return symbols, imports, header


def _robot_keywords(lines: list[str], rel: str) -> list[Symbol]:
    out: list[Symbol] = []
    section = ""
    for i, line in enumerate(lines):
        if line.startswith("***"):
            section = line.strip("* ").lower()
            continue
        if section in {"keywords", "test cases", "tasks"} and line and not line[0].isspace() and not line.startswith("#"):
            kind = "function" if section == "keywords" else "test"
            out.append(Symbol(line.strip(), kind, rel, i + 1))
    return out
