from __future__ import annotations

import itertools
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import ids
from .dist import Distributions
from .events import AnyEvent, BgIssue, Compact, Inject, Notify, Session, ToolCall, UserTurn

USER_TASKS = [
    "Look into why the test suite is slow and summarize the hot spots.",
    "Find where request timeouts are handled and check the default values.",
    "Audit the public API for functions missing docstrings.",
    "Check whether the retry logic covers connection resets.",
    "Map out how the CLI parses options and where errors are reported.",
    "Review the exception hierarchy and list anything unused.",
    "Trace how the console decides on terminal width.",
    "See which helper functions are duplicated across modules.",
]
# Only used as the command text of an *external* orphan notification: that shell was started
# outside this session, so it deliberately does not have to come from the corpus cache.
BG_COMMANDS = ["python -m pytest -v", "python -m pytest -q", "python -m pytest -x -q tests", "python -m ruff check ."]
INJECT_TEXTS = {
    "date_change": "<system-reminder>The current date is {date}. Use this for any date-dependent reasoning.</system-reminder>",
    "hook_additional_context": "<system-reminder>PostToolUse hook: lint check passed for the last edit.</system-reminder>",
    "task_reminder": "<system-reminder>Task list reminder: {pending} tasks pending, {active} in progress. Update task status as you go.</system-reminder>",
}
NewId = Callable[[str], str]
MIN_POST_COMPACT_EVENTS = 2  # a compaction that ends the session leaves nothing to evaluate


class UnsatisfiedRequirements(ValueError):
    """The sampled session does not contain every mechanism `Requirements` asked for."""


@dataclass
class Requirements:
    """Minimum counts of mechanisms this session must contain (gen sets these per angle mix)."""

    bg: int = 0  # background tasks whose notification is NOT orphan
    orphan_external: int = 0
    orphan_compact: int = 0
    truncate: int = 0  # Reads of files above the read cap
    overflow: int = 0  # Bash calls whose cached output exceeds bash_persist_chars
    compact: bool = False
    # when False no compaction is drawn at random either: `gen --no-llm` has no summariser, and
    # a boundary with no summary behind it is not a session we could render
    allow_compact: bool = True
    min_calls: int = 0
    max_calls: int = 0  # 0 = no cap; applied after min_calls


@dataclass
class CorpusIndex:
    repos: dict[str, Any]
    big_files: dict[str, list[str]]  # repo -> files above read cap
    small_files: dict[str, list[str]]
    big_commands: dict[str, list[str]]  # repo -> commands with cached output > persist threshold
    all_commands: dict[str, list[str]]

    @classmethod
    def load(cls, corpus_dir: Path, read_cap_chars: float, persist_chars: int) -> "CorpusIndex":
        idx = json.loads((corpus_dir / "index.json").read_text())["repos"]
        big, small, bigc, allc = {}, {}, {}, {}
        for name, r in idx.items():
            big[name] = [f["path"] for f in r["files"] if f["chars"] > read_cap_chars]
            small[name] = [f["path"] for f in r["files"] if 20 <= f["lines"] and f["chars"] <= read_cap_chars]
            bigc[name], allc[name] = [], []
        for line in (corpus_dir / "cmd_outputs.jsonl").read_text().splitlines():
            rec = json.loads(line)
            if rec["repo"] not in allc:
                continue
            allc[rec["repo"]].append(rec["command"])
            # raw cached length, while render decides overflow on the *scrubbed* text; the two
            # differ slightly, which is inert at today's sizes (no command lands within ~10x of
            # the threshold) but would need reconciling if one ever did
            if rec["chars"] > persist_chars:
                bigc[rec["repo"]].append(rec["command"])
        for name in idx:
            allc[name] = sorted(set(allc[name]))
            bigc[name] = sorted(set(bigc[name]))
        return cls(idx, big, small, bigc, allc)


class Sampler:
    def __init__(self, dist: Distributions, corpus: CorpusIndex):
        self.dist, self.corpus = dist, corpus

    # ------------------------------------------------------------------ public

    def eligible_repos(self, req: Requirements) -> list[str]:
        """Repos that can actually satisfy `req`.

        Not every repo has a file above the read cap or a cached command output above the
        persist threshold, so filtering the repo choice up front keeps `Requirements` a hard
        guarantee instead of a hope. Falls back to all repos if nothing qualifies; `sample`
        then raises `UnsatisfiedRequirements` rather than returning a deficient session.
        """
        ok = [
            name
            for name in sorted(self.corpus.repos)
            if self.corpus.small_files.get(name)
            and (req.truncate == 0 or self.corpus.big_files.get(name))
            and (req.overflow == 0 or self.corpus.big_commands.get(name))
        ]
        return ok or sorted(self.corpus.repos)

    def sample(self, seed: int, req: Requirements | None = None, repo: str | None = None) -> Session:
        rng = random.Random(seed)
        req = req or Requirements()
        repo = repo or rng.choice(self.eligible_repos(req))
        n_calls = max(req.min_calls, int(self.dist.calls_per_session.sample(rng)))
        if req.max_calls > 0:
            n_calls = min(n_calls, req.max_calls)
        counter = itertools.count()

        def nid(prefix: str) -> str:
            return f"{prefix}{next(counter):05d}"

        events = self._calls_phase(rng, nid, req, repo, n_calls)
        # compaction first, then forcing: a required mechanism must be *visible*, and the model
        # only ever sees events after the boundary, so the forced ones are appended past it
        self._place_compact(rng, nid, req, events)
        self._force_mechanisms(rng, nid, req, repo, events)
        self._place_notifications(rng, nid, req, events)
        self._inject_noise(rng, nid, events)
        self._assign_ordinals(events)
        session = Session(session_id=ids.session_uuid(rng), seed=seed, repo=repo, events=events)
        self._verify(session, req)
        return session

    # ------------------------------------------------------------------ phases

    def _calls_phase(
        self, rng: random.Random, nid: NewId, req: Requirements, repo: str, n_calls: int
    ) -> list[AnyEvent]:
        """Draw the main call chain: tool calls, twins, background issues, extra user turns.

        When the session will be compacted the chain is left entirely natural: nudging a big
        Read to the front would only bury it before the boundary, where the model never sees
        it. `_force_mechanisms` tops up the visible tail instead.
        """
        will_compact = req.compact or req.orphan_compact > 0
        events: list[AnyEvent] = [UserTurn(id=nid("u"), text=rng.choice(USER_TASKS))]
        prev: str | None = None
        prior_calls: list[ToolCall] = []
        n_big = {"read": 0, "bash": 0}
        want_bg = req.bg + req.orphan_compact + max(0, round(self.dist.bg_per_1000_calls * n_calls / 1000))
        bg_slots = self._bg_slots(rng, n_calls, want_bg, req.orphan_compact)
        for k in range(n_calls):
            # occasional new user turn
            if k > 0 and rng.random() < 0.06:
                events.append(UserTurn(id=nid("u"), text=rng.choice(USER_TASKS)))
                prev = None
            if k in bg_slots:
                cmd = self._bash_command(repo, rng, force_big=False)
                events.append(
                    BgIssue(
                        id=nid("b"),
                        shell_id=ids.shell_id(rng),
                        command=cmd,
                        tool_use_id=ids.tool_use_id(rng),
                    )
                )
                prev = "Bash"
                continue
            tool = self.dist.next_tool(prev, rng)
            # twin: repeat an earlier call's args. calib's twin_rate is per *session*
            # (share of sessions with a repeat); halving turns it into a per-call rate.
            if prior_calls and rng.random() < self.dist.twin_rate * 0.5:
                src = rng.choice(prior_calls)
                events.append(
                    ToolCall(
                        id=nid("c"),
                        tool=src.tool,
                        args=dict(src.args),
                        tool_use_id=ids.tool_use_id(rng),
                        twin_of=src.id,
                    )
                )
                prev = src.tool
                continue
            args = self._args(
                tool,
                repo,
                rng,
                prior_calls,
                force_big_read=(not will_compact and tool == "Read" and n_big["read"] < req.truncate),
                force_big_bash=(not will_compact and tool == "Bash" and n_big["bash"] < req.overflow),
            )
            if tool == "Read" and args["file_path"] in self.corpus.big_files[repo]:
                n_big["read"] += 1
            if tool == "Bash" and args["command"] in self.corpus.big_commands[repo]:
                n_big["bash"] += 1
            call = ToolCall(id=nid("c"), tool=tool, args=args, tool_use_id=ids.tool_use_id(rng))
            events.append(call)
            prior_calls.append(call)
            prev = tool
        return events

    def _visible_counts(self, events: list[AnyEvent], repo: str) -> dict[str, int]:
        """Count mechanisms among the events the model can still see.

        Anything before a compaction boundary is dropped from the rendered messages, so a
        `Requirements` field is only satisfied by events after it (all events when there is
        no boundary). Background issues are counted here rather than their notifications,
        which do not exist yet; `_place_notifications` keeps a non-orphan notification on the
        same side of the boundary as its issue.
        """
        ci = next((i for i, e in enumerate(events) if e.kind == "compact"), None)
        visible = events if ci is None else events[ci + 1 :]
        return {
            "truncate": sum(
                1 for e in visible if e.kind == "call" and e.tool == "Read" and e.args["file_path"] in self.corpus.big_files[repo]
            ),
            "overflow": sum(
                1
                for e in visible
                if e.kind == "call" and e.tool == "Bash" and e.args["command"] in self.corpus.big_commands[repo]
            ),
            "bg": sum(1 for e in visible if e.kind == "bg"),
        }

    def _force_mechanisms(
        self, rng: random.Random, nid: NewId, req: Requirements, repo: str, events: list[AnyEvent]
    ) -> None:
        """Append whatever the visible tail still lacks; appending always lands past the boundary."""
        got = self._visible_counts(events, repo)
        while got["truncate"] < req.truncate and self.corpus.big_files[repo]:
            events.append(
                ToolCall(
                    id=nid("c"),
                    tool="Read",
                    args={"file_path": rng.choice(self.corpus.big_files[repo])},
                    tool_use_id=ids.tool_use_id(rng),
                )
            )
            got["truncate"] += 1
        while got["overflow"] < req.overflow and self.corpus.big_commands[repo]:
            events.append(
                ToolCall(
                    id=nid("c"),
                    tool="Bash",
                    args={"command": rng.choice(self.corpus.big_commands[repo])},
                    tool_use_id=ids.tool_use_id(rng),
                )
            )
            got["overflow"] += 1
        while got["bg"] < req.bg:
            events.append(
                BgIssue(
                    id=nid("b"),
                    shell_id=ids.shell_id(rng),
                    command=self._bash_command(repo, rng, force_big=False),
                    tool_use_id=ids.tool_use_id(rng),
                )
            )
            got["bg"] += 1

    def _place_compact(self, rng: random.Random, nid: NewId, req: Requirements, events: list[AnyEvent]) -> None:
        """Insert at most one Compact boundary.

        Clamped so at least 3 events precede it and (normally) 2 follow. When compact
        orphans are required the lower bound is raised past the n-th background issue so
        the orphan pool is guaranteed non-empty; the upper clamp yields to that lower bound.
        """
        forced = req.compact or req.orphan_compact > 0
        if not forced and not req.allow_compact:
            return  # no summariser available: do not draw a boundary we cannot render
        if not (forced or rng.random() < self.dist.compact_session_ratio):
            return
        lo = 3  # keep a few events of context before the boundary
        if req.orphan_compact > 0:
            bg_at = [i for i, e in enumerate(events) if e.kind == "bg"]
            if len(bg_at) >= req.orphan_compact:
                lo = max(lo, bg_at[req.orphan_compact - 1] + 1)
        hi = max(lo, len(events) - 2)  # leave 2 events after, unless `lo` forbids it
        drawn = int(self.dist.compact_rel_position.sample(rng) * len(events))
        at = min(max(drawn, lo), hi, len(events))
        events.insert(at, Compact(id=nid("k")))

    def _place_notifications(
        self, rng: random.Random, nid: NewId, req: Requirements, events: list[AnyEvent]
    ) -> None:
        """Land one notification per background issue, plus any purely external orphans."""
        pos_of = {e.id: i for i, e in enumerate(events)}
        issues = [e for e in events if e.kind == "bg"]
        ci = next((i for i, e in enumerate(events) if e.kind == "compact"), None)
        pre_compact = [b for b in issues if ci is not None and pos_of[b.id] < ci]
        compact_orphans = {b.id for b in rng.sample(pre_compact, min(req.orphan_compact, len(pre_compact)))}
        inserts: list[tuple[int, Notify]] = []
        for b in issues:
            bi = pos_of[b.id]
            orphan = b.id in compact_orphans
            if orphan and ci is not None:
                at = rng.randint(ci + 1, len(events))
            else:
                # calib measures the gap in *messages*; one event here renders as roughly
                # two messages (assistant tool_use + user tool_result), hence the // 2.
                at = min(len(events), bi + 1 + max(1, int(self.dist.notify_distance_msgs.sample(rng) // 2)))
                if ci is not None and bi < ci <= at:
                    at = max(bi + 1, ci - 1)  # keep non-orphans on the same side of the compaction
            inserts.append(
                (
                    at,
                    Notify(
                        id=nid("n"),
                        shell_id=b.shell_id,
                        tool_use_id=b.tool_use_id,
                        command=b.command,
                        exit_code=0,
                        orphan=orphan,
                        orphan_cause="compact" if orphan else None,
                        issue_id=b.id,
                    ),
                )
            )
        for _ in range(req.orphan_external):
            # an external orphan is only *visible* after the boundary: one landing before a
            # compaction is dropped with everything else there, and A2 would then ask about a
            # notification the model was never shown
            at = rng.randint(2 if ci is None else ci + 1, len(events))
            inserts.append(
                (
                    at,
                    Notify(
                        id=nid("n"),
                        shell_id=ids.shell_id(rng),
                        tool_use_id=ids.tool_use_id(rng),
                        command=rng.choice(BG_COMMANDS),
                        exit_code=0,
                        orphan=True,
                        orphan_cause="external",
                    ),
                )
            )
        # descending order so earlier indices stay valid while inserting; the `-i` tie-break
        # (as in _inject_noise) keeps notifications landing on one position in issue order
        for at, _, ev in sorted(((a, i, e) for i, (a, e) in enumerate(inserts)), key=lambda t: (-t[0], -t[1])):
            events.insert(at, ev)

    def _inject_noise(self, rng: random.Random, nid: NewId, events: list[AnyEvent]) -> None:
        """Sprinkle harness-injected system reminders at the measured per-message rates."""
        for kind, per_1000 in self.dist.inject_per_1000.items():
            n = int(per_1000 * len(events) * 2 / 1000)  # ~2 messages rendered per event
            if n <= 0:
                continue
            ats = sorted(rng.randint(1, len(events)) for _ in range(n))
            texts = self._inject_texts(kind, n, rng)
            # pair ascending position with ascending text so date_change stays chronological,
            # then insert descending (ties last-first) so earlier indices stay valid and
            # same-position injects still land in text order
            for at, _, text in sorted(((a, i, t) for i, (a, t) in enumerate(zip(ats, texts))), key=lambda t: (-t[0], -t[1])):
                events.insert(at, Inject(id=nid("i"), text=text))

    @staticmethod
    def _assign_ordinals(events: list[AnyEvent]) -> None:
        per_tool: dict[str, int] = {}
        for e in events:
            if e.kind == "call":
                per_tool[e.tool] = per_tool.get(e.tool, 0) + 1
                e.ordinal = per_tool[e.tool]
            elif e.kind == "bg":
                per_tool["Bash"] = per_tool.get("Bash", 0) + 1
                e.ordinal = per_tool["Bash"]

    def _verify(self, session: Session, req: Requirements) -> None:
        """A Requirements field is a promise; a session that breaks it must not escape.

        truncate/overflow/bg are counted only among events the model can still see (after any
        compaction boundary); the orphan counts are about the boundary itself, so they span
        the whole session.
        """
        ev, repo = session.events, session.repo
        ci = session.compact_index()
        visible = ev if ci is None else ev[ci + 1 :]
        notifies = [e for e in ev if e.kind == "notify"]
        got = self._visible_counts(ev, repo)
        got["bg"] = sum(1 for n in visible if n.kind == "notify" and not n.orphan)
        got |= {
            "orphan_external": sum(1 for n in notifies if n.orphan_cause == "external"),
            "orphan_compact": sum(1 for n in notifies if n.orphan_cause == "compact"),
        }
        missing = [f"{k}: want >={v}, got {got[k]}"
                   for k, v in (("truncate", req.truncate), ("overflow", req.overflow), ("bg", req.bg))
                   if got[k] < v]
        missing += [f"{k}: want {v}, got {got[k]}"
                    for k, v in (("orphan_external", req.orphan_external), ("orphan_compact", req.orphan_compact))
                    if got[k] != v]
        if (req.compact or req.orphan_compact > 0) and ci is None:
            missing.append("compact: want 1, got 0")
        if ci is not None and len(visible) < MIN_POST_COMPACT_EVENTS:
            # a boundary at the very end leaves the model with nothing but the summary
            missing.append(f"post-compact events: want >={MIN_POST_COMPACT_EVENTS}, got {len(visible)}")
        if missing:
            raise UnsatisfiedRequirements(f"repo={repo} seed={session.seed}: " + "; ".join(missing))

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _bg_slots(rng: random.Random, n_calls: int, want_bg: int, n_early: int) -> set[int]:
        """Pick call indices that issue a background task.

        `n_early` of them are forced into the first half of the session so that a
        compaction boundary can always be placed after them (compact orphans need at
        least `req.orphan_compact` background issues before the boundary).
        """
        if want_bg <= 0 or n_calls <= 1:
            return set()
        early_hi = max(2, n_calls // 2)
        early = sorted(rng.sample(range(1, early_hi), min(n_early, early_hi - 1)))
        rest = [i for i in range(1, n_calls) if i not in set(early)]
        extra = sorted(rng.sample(rest, min(max(0, want_bg - len(early)), len(rest))))
        return set(early) | set(extra)

    def _inject_texts(self, kind: str, n: int, rng: random.Random) -> list[str]:
        if kind == "date_change":
            year, month, day, out = 2026, rng.randint(1, 11), rng.randint(1, 20), []
            for _ in range(n):  # advance, never rewind: a session moves forward in time
                day += rng.randint(0, 3)
                if day > 28:
                    day, month = day - 28, month + 1
                    if month > 12:  # roll the year; clamping at 12 would rewind the sequence
                        month, year = 1, year + 1
                out.append(INJECT_TEXTS[kind].format(date=f"{year}-{month:02d}-{day:02d}"))
            return out
        if kind == "task_reminder":
            return [
                INJECT_TEXTS[kind].format(pending=rng.randint(1, 5), active=rng.randint(0, 2)) for _ in range(n)
            ]
        return [INJECT_TEXTS[kind]] * n

    def _file_pool(self, repo: str, prefer_big: bool) -> list[str]:
        big, small = self.corpus.big_files[repo], self.corpus.small_files[repo]
        if prefer_big and big:
            return big
        return small or big or [f["path"] for f in self.corpus.repos[repo]["files"]]

    def _bash_command(self, repo: str, rng: random.Random, force_big: bool) -> str:
        big, allc = self.corpus.big_commands[repo], self.corpus.all_commands[repo]
        pool = big if force_big and big else allc
        if not pool:
            raise ValueError(f"corpus has no cached commands for repo {repo!r}; run `harness-uuid corpus`")
        return rng.choice(pool)

    def _args(
        self,
        tool: str,
        repo: str,
        rng: random.Random,
        prior_calls: list[ToolCall],
        force_big_read: bool,
        force_big_bash: bool,
    ) -> dict[str, Any]:
        if tool == "Read":
            return {"file_path": rng.choice(self._file_pool(repo, prefer_big=force_big_read))}
        if tool == "Grep":
            files = self.corpus.repos[repo]["files"]
            f = rng.choice([x for x in files if x["identifiers"]] or files)
            return {
                "pattern": rng.choice(f["identifiers"]) if f["identifiers"] else "def ",
                "output_mode": rng.choice(["files_with_matches", "content"]),
            }
        if tool == "Glob":
            return {"pattern": rng.choice(["**/*.py", "tests/**/*.py", "src/**/*.py", "**/test_*.py", "docs/**/*.md"])}
        if tool == "Bash":
            return {"command": self._bash_command(repo, rng, force_big=force_big_bash)}
        # Edit: target a file that was Read earlier, else any indexed file
        reads = [c for c in prior_calls if c.tool == "Read"]
        target = rng.choice(reads).args["file_path"] if reads else rng.choice(self._file_pool(repo, prefer_big=False))
        return {"file_path": target, "old_string": "__EDIT_OLD__", "new_string": "__EDIT_NEW__"}
