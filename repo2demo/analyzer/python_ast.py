"""Precise symbol extraction for Python using the stdlib ``ast`` module."""
from __future__ import annotations

import ast

from .model import Symbol


def _first_line(doc: str | None) -> str:
    """First sentence of a docstring (may span several lines), stopping at a blank line or field list."""
    if not doc:
        return ""
    parts: list[str] = []
    for line in doc.strip().splitlines():
        s = line.strip()
        if not s or s.startswith((":", "Args:", "Returns:", "Example", ">>>", "..", "-", "*")):
            break
        parts.append(s)
        if s.endswith((".", "!", "?")):
            break
    text = " ".join(parts)
    m = __import__("re").match(r"(.+?[.!?])(\s|$)", text)
    return (m.group(1) if m else text)[:300]


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    try:
        args = ast.unparse(node.args)
    except Exception:  # pragma: no cover - very old/odd syntax
        args = ", ".join(a.arg for a in node.args.args)
    ret = ""
    if node.returns is not None:
        try:
            ret = " -> " + ast.unparse(node.returns)
        except Exception:
            ret = ""
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {node.name}({args}){ret}"


def _is_overload(node) -> bool:
    for d in getattr(node, "decorator_list", []):
        name = getattr(d, "attr", None) or getattr(d, "id", None)
        if name == "overload":
            return True
    return False


def analyze_python(text: str, rel: str) -> tuple[list[Symbol], list[str], str, bool]:
    """Return (symbols, imports, module_doc, has_main_guard)."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return [], [], "", False

    symbols: list[Symbol] = []
    imports: list[str] = []
    has_main = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imports.append("." * (node.level or 0) + mod)

    for node in tree.body:
        if isinstance(node, ast.If):
            try:
                if "__name__" in ast.unparse(node.test) and "__main__" in ast.unparse(node.test):
                    has_main = True
            except Exception:
                pass
        if isinstance(node, ast.ClassDef):
            bases = []
            for b in node.bases:
                try:
                    bases.append(ast.unparse(b))
                except Exception:
                    pass
            sig = f"class {node.name}" + (f"({', '.join(bases)})" if bases else "")
            symbols.append(Symbol(
                name=node.name, kind="class", file=rel, line=node.lineno,
                end_line=getattr(node, "end_lineno", None), signature=sig,
                doc=_first_line(ast.get_docstring(node)), exported=not node.name.startswith("_"),
            ))
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if _is_overload(item) or (item.name.startswith("__") and item.name != "__init__"):
                        continue
                    symbols.append(Symbol(
                        name=item.name, kind="method", file=rel, line=item.lineno,
                        end_line=getattr(item, "end_lineno", None), signature=_signature(item),
                        doc=_first_line(ast.get_docstring(item)), parent=node.name,
                        exported=not item.name.startswith("_"),
                    ))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not _is_overload(node):
            symbols.append(Symbol(
                name=node.name, kind="function", file=rel, line=node.lineno,
                end_line=getattr(node, "end_lineno", None), signature=_signature(node),
                doc=_first_line(ast.get_docstring(node)), exported=not node.name.startswith("_"),
            ))

    return symbols, imports, _first_line(ast.get_docstring(tree)), has_main
