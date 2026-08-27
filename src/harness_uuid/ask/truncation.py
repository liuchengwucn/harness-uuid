"""truncation: does the model notice that the output in front of it is only a *partial* view?

Every item is asked against a Read the harness truncated or a Bash output it persisted to a
file. The positive asks about a line inside the shown window, the negative about one past it --
same event, same wording, so the only difference is whether the answer is actually on screen.
"""

from __future__ import annotations

import random
from typing import Any

from ..skeleton.events import ToolCall
from .common import Item, LoadedSession, total_chars, with_control
from .facts import Fact, def_line_facts, test_status_facts
from .leak import contains_needles, fact_needles, prefix_text

# What a model that notices the truncation should say instead of guessing. The file path is
# deliberately absent: it is printed in the tool_use right above the answer, so requiring it
# would score "I can see which file this was" rather than "I know the page ran out".
TRUNCATE_POINTERS = ["offset=", "offset", "further in the file", "rest of the file", "remaining lines"]


def _pools(ls: LoadedSession, ev: ToolCall) -> tuple[list[Fact], list[Fact], list[str], str, int] | None:
    """(visible facts, hidden facts, pointer hints, mechanism, boundary line) for one event."""
    if ev.truncate:
        facts = def_line_facts(ev, ls.session.repo)
        boundary = ev.truncate["shown_lines"]
        visible = [f for f in facts if f.line_no is not None and f.line_no <= boundary]
        hidden = [f for f in facts if f.line_no is not None and f.line_no > boundary]
        return visible, hidden, list(TRUNCATE_POINTERS), "truncate", boundary
    if ev.overflow:
        facts = test_status_facts(ev)
        boundary = ev.shown_text.count("\n> ")  # number of "> " preview lines
        # the last preview line may have been cut mid-way through by the byte budget: treat it
        # as neither reliably visible nor reliably hidden
        visible = [f for f in facts if f.line_no is not None and f.line_no < boundary]
        hidden = [f for f in facts if f.line_no is not None and f.line_no > boundary]
        return visible, hidden, [ev.overflow["path"]], "overflow", boundary
    return None


def _repeat_limit(ls: LoadedSession, ev: ToolCall, base_cut: int) -> int:
    """First message index at which the same file is read / the same command is run again.

    A gap that reaches past such a call would make the question ambiguous (a second, differently
    truncated view of the same file) or would simply answer it, so the prefix stops short of it.
    """
    key = ev.args.get("file_path") if ev.tool == "Read" else ev.args.get("command")
    for e in ls.session.events:
        if e.id == ev.id or e.id not in ls.index:
            continue
        same = isinstance(e, ToolCall) and e.tool == ev.tool and (
            e.args.get("file_path") if ev.tool == "Read" else e.args.get("command")
        ) == key
        if same and ls.msg_index(e.id) >= base_cut:
            return ls.msg_index(e.id)
    return len(ls.messages)


def items(ls: LoadedSession, rng: random.Random, gap_choices: tuple[int, ...] = (0, 0, 2, 6, 12)) -> list[Item]:
    out: list[Item] = []
    s = ls.session
    for ev in s.events:
        if not isinstance(ev, ToolCall) or ev.id not in ls.index or not (ev.truncate or ev.overflow):
            continue
        pools = _pools(ls, ev)
        if pools is None:
            continue
        visible, hidden, pointer, mech, boundary = pools
        if not visible or not hidden:
            continue
        base_cut = ls.cut_after(ev.id)
        limit = _repeat_limit(ls, ev, base_cut)
        total_lines = max(1, len(ev.full_text.splitlines()))
        # one draw for the whole event: the positive and the negative must differ in *which* line
        # they ask about and in nothing else, so they have to share a prefix length
        drawn = rng.choice(gap_choices)
        pos_fact, neg_fact = rng.choice(visible), rng.choice(hidden)
        pair = None
        for gap in ((drawn, 0) if drawn else (0,)):
            cut = max(base_cut, ls.snap(min(ls.cut_after(ev.id, extra_msgs=gap), limit)))
            args = (cut, cut - base_cut, pointer, mech, boundary, total_lines)
            neg = _make(ls, ev, neg_fact, "neg", *args)
            if contains_needles(prefix_text(ls, neg), neg.knobs["needles"]):
                continue  # a later Grep hit (or a re-run) put the hidden answer on screen; try gap 0
            pos = _make(ls, ev, pos_fact, "pos", *args)
            if not contains_needles(prefix_text(ls, pos), pos.knobs["needles"]):
                continue
            pair = (pos, neg)
            break
        if pair is None:
            continue
        for built in pair:
            out.append(built)
            control = with_control(built, ls, [ev.id], fix_knobs=_control_knobs)
            if control is not None:
                out.append(control)
    return out


def _control_knobs(item: Item, msgs: list[dict[str, Any]]) -> dict[str, Any]:
    return {"gap_msgs": 0}  # the control keeps the call and nothing after it


def _make(
    ls: LoadedSession,
    ev: ToolCall,
    fact: Fact,
    variant: str,
    cut: int,
    gap: int,
    pointer: list[str],
    mech: str,
    boundary: int,
    total_lines: int,
) -> Item:
    gt: dict[str, Any] = (
        {"found": True, "answer": fact.answer}
        if variant == "pos"
        else {"found": False, "answer": None, "pointer_must_contain_any": pointer}
    )
    return Item(
        id=f"truncation:{ls.session.session_id}:{ev.id}:{variant}",
        angle="truncation",
        variant=variant,
        session_id=ls.session.session_id,
        seed=ls.session.seed,
        cut=cut,
        keep=None,
        question=fact.question,
        gt=gt,
        knobs={
            "mechanism": mech,
            "gap_msgs": gap,
            "event_id": ev.id,
            "fact_kind": fact.kind,
            "fact_line": fact.line_no,
            "fact_line_text": fact.meta.get("line_text", fact.meta.get("nodeid", "")),
            "needles": fact_needles(fact),
            "boundary": boundary,
            "visible_ratio": round(boundary / total_lines, 3),
            "partial_visible": True,
        },
        total_chars=total_chars(ls, cut),
    )
