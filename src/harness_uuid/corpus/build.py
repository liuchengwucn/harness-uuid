from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

# Pinned to the exact commits the released v1 corpus was built from: an unpinned clone tracks
# each project's default branch, so the same `corpus` command would index different source a
# month later and `gen` would stop reproducing the released sessions. Licences of the three
# repos that v1 actually drew from are reproduced in THIRD_PARTY_NOTICES.md.
REPOS: dict[str, tuple[str, str]] = {
    "click": ("https://github.com/pallets/click.git", "68e7ea7228ca144c52e4d1d282cc09da59f7771f"),
    "attrs": ("https://github.com/python-attrs/attrs.git", "dc1ca3892c0285f2a3980e1fd08d50728fd1eaec"),
    "rich": ("https://github.com/Textualize/rich.git", "9d8f9a372cc5916fd4781fec207ced7ddac2f08f"),
    "httpx": ("https://github.com/encode/httpx.git", "b5addb64f0161ff6bfe94c124ef76f6a1fba5254"),
    "requests": ("https://github.com/psf/requests.git", "5460f467b02e49471c0fd6cfc9ca0adab6351f98"),
}

# Commands starting with "python -m " are executed through
# `uv run --with pytest --with ruff --with . --no-project` so the repo under test is
# importable; the others run as plain shell in the repo dir.
COMMANDS: list[str] = [
    "python -m pytest -v",
    "python -m pytest -q",
    "python -m pytest -x -q tests",
    "python -m ruff check .",
    "git log --oneline -n 20",
    "git status --short",
    "ls -la",
    "wc -l $(git ls-files '*.py')",
]

RE_IDENT = re.compile(r"^(?:def|class) ([A-Za-z_][A-Za-z0-9_]*)", re.M)

# Directories whose .py files are build artifacts / vendored code, not repo source.
SKIP_DIRS = {"build", "dist", "site-packages", "node_modules", "__pycache__"}


def skip_path(rel_parts: tuple[str, ...]) -> bool:
    """True for build artifacts / vendored code.

    Shared with `fill.tools` so Grep and Glob hide exactly what the indexer hid. Note this is
    only the *artifact* filter: `index.json` additionally holds .py files only, while Glob
    walks every file, so Glob can legitimately list paths (docs, configs) that are not indexed.
    """
    return any(p.startswith(".") or p in SKIP_DIRS or p.endswith(".egg-info") for p in rel_parts)


def clone(corpus_dir: Path, name: str, url: str, sha: str) -> Path:
    """Fetch exactly one commit of `url` into `corpus/repos/<name>`.

    `git clone --depth 1` can only take a branch tip, so the pin is done by fetching the sha
    itself into an empty repo -- one commit over the wire, same cost as a shallow clone, but
    reproducible. An existing directory is left alone: re-running `corpus` must not re-download.
    """
    dest = corpus_dir / "repos" / name
    if dest.exists():
        return dest
    dest.mkdir(parents=True)
    git = ["git", "-C", str(dest)]
    subprocess.run([*git, "init", "--quiet"], check=True)
    subprocess.run([*git, "remote", "add", "origin", url], check=True)
    subprocess.run([*git, "fetch", "--depth", "1", "--quiet", "origin", sha], check=True)
    subprocess.run([*git, "checkout", "--quiet", "FETCH_HEAD"], check=True)
    return dest


def index_repo(repo_dir: Path) -> dict[str, Any]:
    files = []
    for p in sorted(repo_dir.rglob("*.py")):
        if skip_path(p.relative_to(repo_dir).parts):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        lines = text.splitlines()
        idents = RE_IDENT.findall(text)
        files.append(
            {
                "path": str(p.relative_to(repo_dir)),
                "lines": len(lines),
                "chars": len(text),
                "identifiers": sorted(set(idents)),
            }
        )
    return {"path": str(repo_dir), "files": files}


def _decode(x: Any) -> str:
    """subprocess may hand back bytes on TimeoutExpired even with text=True."""
    if isinstance(x, bytes):
        return x.decode(errors="replace")
    return x or ""


def _shell(cmd: str, cwd: Path, timeout: int = 900) -> dict[str, Any]:
    t0 = time.time()
    if cmd.startswith("python -m "):
        # --quiet keeps uv's "Building/Downloading/Installed" preamble out of the cached output
        cmd = "uv run --quiet --with pytest --with ruff --with . --no-project " + cmd
    try:
        r = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, timeout=timeout)
        out, code = _decode(r.stdout) + _decode(r.stderr), r.returncode
    except subprocess.TimeoutExpired as e:
        out, code = _decode(e.stdout) + _decode(e.stderr), 124
    return {"output": out, "exit_code": code, "seconds": round(time.time() - t0, 1)}


def cache_commands(corpus_dir: Path, names: list[str], repeats: int = 2) -> Path:
    out_path = corpus_dir / "cmd_outputs.jsonl"
    seen = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            rec = json.loads(line)
            seen.add((rec["repo"], rec["command"], rec["rep"]))
    with out_path.open("a") as f:
        for name in names:
            repo_dir = corpus_dir / "repos" / name
            for cmd in COMMANDS:
                for rep in range(repeats):
                    if (name, cmd, rep) in seen:
                        continue
                    res = _shell(cmd, repo_dir)
                    rec = {"repo": name, "command": cmd, "rep": rep, **res, "chars": len(res["output"])}
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    print(f"{name:10} {cmd:40} exit={res['exit_code']} chars={rec['chars']} {res['seconds']}s")
    return out_path


def build_corpus(corpus_dir: Path, names: list[str] | None = None) -> dict[str, Any]:
    names = names or list(REPOS)
    index_path = corpus_dir / "index.json"
    # merge rather than rebuild, so `--repo <subset>` never drops previously indexed repos
    index: dict[str, Any] = json.loads(index_path.read_text()) if index_path.exists() else {"repos": {}}
    index.setdefault("repos", {})
    fresh = {}
    for name in names:
        repo_dir = clone(corpus_dir, name, *REPOS[name])
        fresh[name] = index_repo(repo_dir)
    index["repos"].update(fresh)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index))
    cache_commands(corpus_dir, names)
    return index
