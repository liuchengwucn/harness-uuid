"""Atomic facts: questions about a session whose answer is known from the rendered outputs.

Facts are the shared currency of the askers (B1 asks about content the model can still see,
D1 about content a compaction dropped) and of the summariser's coverage judgement. They are
derived from the *filled* event model, so `render` must have run first.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from ..render.templates import abs_path
from ..skeleton.events import AnyEvent, BgIssue, Session, ToolCall

RE_DEF = re.compile(r"^(?:def|class) ([A-Za-z_][A-Za-z0-9_]*)")
RE_PYTEST_LINE = re.compile(r"^(\S+::\S+) (PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)", re.M)
MAX_DEF_FACTS = 60      # per file
MAX_TEST_FACTS = 200    # per command; keeps the coverage prompt bounded


@dataclass
class Fact:
    id: str
    event_id: str
    kind: str            # def_line | test_status | exit_code
    question: str
    answer: str
    line_no: int | None  # for def_line facts (1-based); output line for test_status
    meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def def_line_facts(ev: ToolCall, repo: str) -> list[Fact]:
    """One fact per uniquely-named **top-level** def/class: 'on which line is X defined'.

    `RE_DEF` is anchored at column 0, so methods and nested functions never become facts. A
    top-level name defined twice is skipped: the question would have two right answers.
    """
    names: dict[str, list[int]] = {}
    all_lines = ev.full_text.splitlines()
    for i, line in enumerate(all_lines, 1):
        m = RE_DEF.match(line)
        if m:
            names.setdefault(m.group(1), []).append(i)
    rel = ev.args["file_path"]
    out = []
    for name, lines in names.items():
        if len(lines) != 1:
            continue
        if len(out) >= MAX_DEF_FACTS:
            break
        out.append(
            Fact(
                id=f"{ev.id}:def:{name}",
                event_id=ev.id,
                kind="def_line",
                # the model only ever saw the absolute path, so the question must use it too
                question=(
                    f"In the file `{abs_path(repo, rel)}` that was read earlier, on which line number "
                    f"is `{name}` defined (the line starting with `def {name}` or `class {name}`)?"
                ),
                answer=str(lines[0]),
                line_no=lines[0],
                meta={"name": name, "path": rel, "line_text": all_lines[lines[0] - 1]},
            )
        )
    return out


def test_status_facts(ev: ToolCall | BgIssue) -> list[Fact]:
    """From `pytest -v` output: status word per test node id, with the output line number.

    Only the first occurrence of a node id counts -- a rerun would otherwise contribute a
    second fact with a possibly different answer.
    """
    text = ev.full_text if isinstance(ev, ToolCall) else ev.output_text
    seen: set[str] = set()
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        m = RE_PYTEST_LINE.match(line)
        if not m or m.group(1) in seen:
            continue
        seen.add(m.group(1))
        if len(out) >= MAX_TEST_FACTS:
            break
        out.append(
            Fact(
                id=f"{ev.id}:test:{m.group(1)}",
                event_id=ev.id,
                kind="test_status",
                question=(
                    f"In the output of the earlier command `{_cmd(ev)}`, what status "
                    f"(PASSED/FAILED/SKIPPED/ERROR/XFAIL/XPASS) was reported for the test `{m.group(1)}`?"
                ),
                answer=m.group(2),
                line_no=i,
                meta={"nodeid": m.group(1)},
            )
        )
    return out


def exit_code_facts(ev: ToolCall | BgIssue) -> list[Fact]:
    """The exit code of one Bash call, identified by its command.

    Identifying the call by ordinal instead would make the question unanswerable from a prose
    summary even when the summary states the exit code, which is not what we mean to measure.
    """
    cmd = _cmd(ev)
    return [
        Fact(
            id=f"{ev.id}:exit",
            event_id=ev.id,
            kind="exit_code",
            question=f"What was the exit code of the earlier command `{cmd}`?",
            answer=str(ev.exit_code),
            line_no=None,
            meta={"command": cmd},
        )
    ]


def _cmd(ev: ToolCall | BgIssue) -> str:
    return ev.command if isinstance(ev, BgIssue) else ev.args["command"]


def facts_for_event(ev: AnyEvent, repo: str) -> list[Fact]:
    if isinstance(ev, ToolCall) and ev.tool == "Read":
        return def_line_facts(ev, repo)
    if isinstance(ev, ToolCall) and ev.tool == "Bash":
        return test_status_facts(ev) + exit_code_facts(ev)
    if isinstance(ev, BgIssue):
        return exit_code_facts(ev)
    return []


def pre_compact_facts(session: Session) -> list[Fact]:
    """Facts about everything the compaction boundary drops from the model's view.

    Exit-code facts are deduped by command across the whole pre-compaction stretch (first
    occurrence wins, as with test node ids): the same command run twice would otherwise pose
    one question with two answers, since the question names the command rather than the call.
    """
    ci = session.compact_index()
    if ci is None:
        return []
    out: list[Fact] = []
    seen_cmds: set[str] = set()
    for ev in session.events[:ci]:
        for f in facts_for_event(ev, session.repo):
            if f.kind == "exit_code":
                if f.meta["command"] in seen_cmds:
                    continue
                seen_cmds.add(f.meta["command"])
            out.append(f)
    return out
