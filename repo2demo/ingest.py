"""Resolve a source argument (local path, GitHub URL, ``owner/repo``) to a local directory."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

GITHUB_SHORTHAND = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
GITHUB_TREE = re.compile(r"^(https?://(?:www\.)?github\.com/[^/]+/[^/#?]+?)(?:\.git)?/(?:tree|blob)/([^/]+)(?:/(.*))?$")


class IngestError(RuntimeError):
    pass


@dataclass
class Source:
    root: Path
    label: str  # what the user passed, normalized
    is_remote: bool
    subdir: str = ""


def _is_remote(src: str) -> bool:
    return src.startswith(("http://", "https://", "git@", "ssh://", "git://")) or src.endswith(".git")


def _with_token(url: str) -> str:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token and url.startswith("https://github.com/"):
        return url.replace("https://", f"https://x-access-token:{token}@", 1)
    return url


def resolve_source(src: str, cache_dir: Path, ref: str | None = None, depth: int = 50,
                   refresh: bool = False) -> Source:
    src = src.strip()
    local = Path(src).expanduser()
    if local.exists():
        if not local.is_dir():
            raise IngestError(f"{src} is a file, not a directory")
        return Source(root=local.resolve(), label=str(local.resolve()), is_remote=False)

    subdir = ""
    m = GITHUB_TREE.match(src)
    if m:
        src, ref, subdir = m.group(1), ref or m.group(2), m.group(3) or ""
    if GITHUB_SHORTHAND.match(src) and not _is_remote(src):
        src = f"https://github.com/{src}"
    if not _is_remote(src):
        raise IngestError(f"'{src}' is neither an existing directory nor a git URL")

    url = src[:-1] if src.endswith("/") else src
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", url.split("://")[-1].replace("git@", ""))[-60:]
    key = hashlib.sha1(f"{url}@{ref or ''}".encode()).hexdigest()[:8]
    dest = cache_dir / f"{slug}-{key}"
    if dest.exists() and refresh:
        shutil.rmtree(dest)
    if not dest.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        cmd = ["git", "clone", "--depth", str(depth), "--single-branch", "--filter=blob:limit=2m"]
        if ref:
            cmd += ["--branch", ref]
        cmd += [_with_token(url), str(dest)]
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600)
        if r.returncode != 0:
            shutil.rmtree(dest, ignore_errors=True)
            err = r.stderr.strip().replace(os.environ.get("GITHUB_TOKEN", "\0"), "***")
            raise IngestError(f"git clone failed for {url}: {err[-800:]}")
    root = dest / subdir if subdir else dest
    if not root.is_dir():
        raise IngestError(f"Path '{subdir}' not found in {url}")
    return Source(root=root, label=url + (f"/tree/{ref}" if ref else "") + (f"/{subdir}" if subdir else ""),
                  is_remote=True, subdir=subdir)
