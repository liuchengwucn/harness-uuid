from __future__ import annotations

import json
import logging
import random
import re
import warnings
from collections import defaultdict
from pathlib import Path

log = logging.getLogger(__name__)

# uv preamble lines. `corpus build` concatenates stdout+stderr, so uv's progress chatter lands
# as one contiguous block at the *start* or the *end* of a cached output, never in the middle.
PREAMBLE = re.compile(
    r"^\s*(Building|Built|Downloading|Downloaded|Installed|Resolved|Prepared|Uninstalled|Audited|Updating|Updated)\b"
)
SYNTHETIC_HOME = "/Users/dev"
SYNTHETIC_USER = "dev"
MIN_USERNAME_LEN = 6
# A bare-token substitution is blind: rewriting a username that is also an ordinary word would
# corrupt real command output (`root`, `build`, `tests`, ... all appear in pytest/ruff logs).
UNSAFE_USERNAMES = {"dev", "test", "user", "admin", "root", "home", "build", "src", "lib", "tests"}


def synthetic_cwd(repo: str) -> str:
    """Where the synthetic session pretends the clone lives (matches the projects slug)."""
    return f"{SYNTHETIC_HOME}/Projects/{repo}"


def _strip_preamble(text: str) -> str:
    lines = text.splitlines(keepends=True)
    lo, hi = 0, len(lines)
    while lo < hi and PREAMBLE.match(lines[lo]):
        lo += 1
    while hi > lo and PREAMBLE.match(lines[hi - 1]):
        hi -= 1
    return "".join(lines[lo:hi])


def _clone_path_variants(repo_dir: Path) -> list[str]:
    """Every spelling of the clone path that can appear in a cached output, longest first."""
    s = str(repo_dir.resolve())
    cands = {s}
    at = s.find("/Users/")
    if at > 0:  # a mounted view of the filesystem prefixes the real path: <mount>/Users/...
        cands.add(s[at:])
    if s.startswith("/private/"):
        cands.add(s[len("/private") :])
    else:
        cands.add("/private" + s)
    return sorted(cands, key=len, reverse=True)


def _host_home(corpus_dir: Path) -> str | None:
    """`/Users/<name>` of the machine that built the corpus, derived from its own path."""
    parts = corpus_dir.resolve().parts
    for i, p in enumerate(parts):
        if p == "Users" and i + 1 < len(parts):
            return f"/Users/{parts[i + 1]}"
    return None


class BashCorpus:
    """Cached `harness-uuid corpus` command outputs, scrubbed of host-machine tells."""

    def __init__(self, path: Path, corpus_dir: Path):
        self.corpus_dir = Path(corpus_dir)
        self.by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for line in Path(path).read_text().splitlines():
            rec = json.loads(line)
            self.by_key[(rec["repo"], rec["command"])].append(rec)
        self._warn_unstable_exit_codes()
        repos = {repo for repo, _ in self.by_key}
        # resolving the clone paths hits the filesystem, so do it once rather than per sample
        self.clone_variants = {repo: _clone_path_variants(self.corpus_dir / "repos" / repo) for repo in repos}
        self.host_home = _host_home(self.corpus_dir)
        self.host_user = self._safe_username(self.host_home, repos)

    def _warn_unstable_exit_codes(self) -> None:
        """A command whose cached repetitions disagree makes "same command, same outcome" a lie.

        `ask` leans on that identity: a D1 exit-code fact counts as recovered the moment the same
        command reappears after the boundary, and an A2 negative is labelled a command collision
        on command text alone. Both readings are only sound while a command has one exit code.
        """
        for (repo, command), recs in self.by_key.items():
            codes = sorted({r["exit_code"] for r in recs})
            if len(codes) > 1:
                log.warning(
                    "command %r in repo %s has several cached exit codes %s; ask's "
                    "'same command, same exit code' assumption does not hold for it",
                    command,
                    repo,
                    codes,
                )

    @staticmethod
    def _safe_username(host_home: str | None, repos: set[str]) -> str | None:
        if host_home is None:
            warnings.warn(
                "cannot derive the build machine's home from the corpus path; "
                "host-path scrubbing is disabled and outputs may leak it",
                stacklevel=3,
            )
            return None
        user = host_home.rsplit("/", 1)[1]
        if len(user) < MIN_USERNAME_LEN or user.lower() in UNSAFE_USERNAMES or user in repos:
            warnings.warn(
                f"username {user!r} is too generic to substitute safely; the bare-token scrub is "
                "disabled (paths are still scrubbed) and `ls -la` output may leak it",
                stacklevel=3,
            )
            return None
        return user

    def scrub(self, repo: str, text: str) -> str:
        text = _strip_preamble(text)
        cwd = synthetic_cwd(repo)
        variants = self.clone_variants.get(repo) or _clone_path_variants(self.corpus_dir / "repos" / repo)
        for variant in variants:
            text = text.replace(variant, cwd)
        if self.host_home:
            text = text.replace(self.host_home, SYNTHETIC_HOME)
        if self.host_user:
            # the username also shows up outside paths: `ls -la` prints it in the owner column
            text = re.sub(rf"\b{re.escape(self.host_user)}\b", SYNTHETIC_USER, text)
        return text

    def sample(self, repo: str, command: str, rng: random.Random) -> tuple[str, int]:
        recs = self.by_key.get((repo, command))
        if not recs:
            return f"bash: {command.split()[0]}: command not found", 127
        r = rng.choice(recs)
        return self.scrub(repo, r["output"]), r["exit_code"]
