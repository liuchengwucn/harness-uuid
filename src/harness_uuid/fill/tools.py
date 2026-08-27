from __future__ import annotations

import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from ..corpus.build import skip_path

MAX_CONTENT_HITS = 500  # cap for Grep output_mode="content" so a result block stays bounded
TRUNCATED = "(Results are truncated. Consider using a more specific path or pattern.)"

# WARNING: these caches key on the repo directory and never invalidate. The corpus clones are
# read-only for the lifetime of a process, but a test that mutates a repo dir after calling
# grep/glob on it will see stale results -- use a fresh tmp dir per case.


@lru_cache(maxsize=8)
def _py_files(repo_dir: Path) -> tuple[tuple[str, str], ...]:
    """(rel_path, text) for every indexable .py file, cached per repo (Grep re-reads a lot)."""
    out: list[tuple[str, str]] = []
    for p in sorted(repo_dir.rglob("*.py")):
        rel = p.relative_to(repo_dir)
        if skip_path(rel.parts):
            continue
        try:
            out.append((str(rel), p.read_text(encoding="utf-8", errors="replace")))
        except OSError:
            continue
    return tuple(out)


@lru_cache(maxsize=8)
def _all_files(repo_dir: Path) -> tuple[str, ...]:
    """Every indexable file, not just .py -- Glob patterns like `docs/**/*.md` need them."""
    return tuple(
        sorted(
            str(p.relative_to(repo_dir))
            for p in repo_dir.rglob("*")
            if p.is_file() and not skip_path(p.relative_to(repo_dir).parts)
        )
    )


@lru_cache(maxsize=64)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    """Translate a glob to a regex with real `**` semantics (fnmatch has none).

    `**/` spans zero or more directories, `*` and `?` stop at a separator. Case-sensitive,
    matching Claude Code's Glob on a case-sensitive checkout.
    """
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append(r"(?:[^/]+/)*")
            i += 3
        elif pattern.startswith("**", i):
            out.append(r".*")
            i += 2
        elif pattern[i] == "*":
            out.append(r"[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append(r"[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


@lru_cache(maxsize=64)
def _search_regex(pattern: str) -> re.Pattern[str]:
    """Corpus identifiers are literal, but a hand-written pattern may be a real regex."""
    if any(c in pattern for c in ".*[]()|+?\\"):
        try:
            return re.compile(pattern)
        except re.error:
            pass
    return re.compile(re.escape(pattern))


def _display(display_root: str, rel: str) -> str:
    return f"{display_root}/{rel}" if display_root else rel


def read_file(repo_dir: Path, rel: str, overlay: Mapping[str, str] | None = None) -> tuple[list[str], str]:
    """Return (lines, full_text). Line-numbered rendering is done by `number_lines`.

    `overlay` holds files an earlier Edit in the same session rewrote; it shadows the clone so
    a later Read sees the edited content, exactly as a real session would.
    """
    if overlay is not None and rel in overlay:
        text = overlay[rel]
    else:
        text = (repo_dir / rel).read_text(encoding="utf-8", errors="replace")
    return text.splitlines(), text


def number_lines(lines: list[str], start: int = 1) -> str:
    # Claude Code Read format as seen in the local corpus: 6-wide right-aligned number + tab
    return "\n".join(f"{i:>6}\t{line}" for i, line in enumerate(lines, start))


def grep(
    repo_dir: Path,
    pattern: str,
    output_mode: str = "files_with_matches",
    max_files: int = 200,
    display_root: str = "",
    overlay: Mapping[str, str] | None = None,
) -> str:
    """`display_root` is prefixed to every path: real Claude Code always prints absolute paths.

    `overlay` shadows the clone for files an earlier Edit rewrote (the lru_cache stays on the
    disk read, so an overlay never pollutes it).
    """
    rx = _search_regex(pattern)
    hits: list[str] = []
    files: list[str] = []
    truncated = False
    for rel, disk_text in _py_files(repo_dir):
        text = overlay[rel] if overlay is not None and rel in overlay else disk_text
        shown = _display(display_root, rel)
        for ln, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                if output_mode == "content":
                    hits.append(f"{shown}:{ln}:{line}")
                    if len(hits) >= MAX_CONTENT_HITS:
                        break
                else:
                    files.append(shown)
                    break
        if len(files) >= max_files or len(hits) >= MAX_CONTENT_HITS:
            truncated = True
            break
    tail = "\n" + TRUNCATED if truncated else ""
    if output_mode == "content":
        return "\n".join(hits) + tail if hits else "No matches found"
    if not files:
        return "No files found"
    return f"Found {len(files)} file{'s' if len(files) != 1 else ''}\n" + "\n".join(files) + tail


def glob(repo_dir: Path, pattern: str, display_root: str = "") -> str:
    # The pattern is matched against the repo-relative path; only the output is absolute.
    rx = _glob_regex(pattern)
    out = [_display(display_root, rel) for rel in _all_files(repo_dir) if rx.match(rel)]
    return "\n".join(out) if out else "No files found"


def edit_result(path: str) -> str:
    return f"The file {path} has been updated successfully."
