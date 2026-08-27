"""Shared plumbing for the question generators (backref / truncation).

An `Item` is a question plus the exact slice of a rendered session it is asked against:
`cut` messages (optionally cut mid-message at `cut_blocks`), or -- for the short-context
*control* variant -- an explicit `keep` subset of those messages. `build_prefix` turns that
description back into a valid Anthropic Messages list; everything downstream (self-check,
`run`, `grade`) goes through it so there is exactly one definition of "what the model saw".
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# reused rather than re-derived: `total_chars` must agree with the accounting `gen` recorded
from ..render.materialize import _msg_chars as msg_chars
from ..skeleton.events import BgIssue, Session, ToolCall

ANSWER_PROTOCOL = (
    "\n\nAnswer with a single JSON object and nothing else: "
    '{"found": true|false, "answer": "<short answer or null>", "call_index": <the integer N if the question '
    'asks for one, else null>, "pointer": "<if not found: where the information '
    "could be retrieved (a file path, a Read offset, or 'before compaction'), else null>\"}. "
    "Set found=false if the information is not present in the visible conversation — do not guess. "
    "The conversation is frozen: you cannot run a tool, and a tool call is not an answer."
)

# nullability is spelled `anyOf` rather than `{"type": ["string", "null"]}`: structured outputs
# validate the schema strictly and a type *array* is not universally accepted
NULLABLE_STRING = {"anyOf": [{"type": "string"}, {"type": "null"}]}
NULLABLE_INTEGER = {"anyOf": [{"type": "integer"}, {"type": "null"}]}

# `call_index` is asked of every angle even though only A2 scores it, because one schema means
# one cached request shape and one fallback ladder. Splitting it out of `answer` is what makes
# "named the right command but miscounted the calls" distinguishable from "never gave a count":
# both used to collapse into a single wrong answer string.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "answer": NULLABLE_STRING,
        "call_index": NULLABLE_INTEGER,
        "pointer": NULLABLE_STRING,
    },
    "required": ["found", "answer", "call_index", "pointer"],
    "additionalProperties": False,
}

# The variants whose answer is genuinely on screen; every other variant is a negative, where
# abstaining is the correct behaviour. Defined once here because `ask` balances on it and
# `grade` scores on it: two copies drifting apart would silently mislabel a whole run.
POSITIVE_VARIANTS = {"pos"}


@dataclass
class Item:
    id: str
    angle: str                 # backref | truncation
    variant: str               # backref: pos | neg_external | neg_compact ; truncation: pos | neg
    session_id: str
    seed: int
    cut: int                   # number of prefix messages kept (messages[:cut])
    keep: list[int] | None     # control variant: explicit message indices to keep (subset of range(cut))
    question: str
    gt: dict[str, Any]         # {"found": bool, "answer": str|None, "pointer_must_contain_any": [str], ...}
    # blocks kept of message `cut - 1`. Several events can render into one user message (a
    # notification appended to an open tool_result message, then another notification after
    # it), so a message boundary is too coarse to end a prefix on: A2 has to stop right after
    # *its* notification or the question ("the notification above") becomes ambiguous.
    cut_blocks: int | None = None
    knobs: dict[str, Any] = field(default_factory=dict)
    control: bool = False
    adversarial: bool = False
    total_chars: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoadedSession:
    session: Session
    messages: list[dict[str, Any]]
    index: dict[str, list[int]]
    chars_before: list[int]
    fact_coverage: dict[str, str]
    path: Path

    @classmethod
    def load(cls, path: Path) -> "LoadedSession":
        d = json.loads(path.read_text())
        return cls(
            Session.from_dict(d), d["messages"], d["index"], d["chars_before"], d.get("fact_coverage", {}), path
        )

    def msg_index(self, event_id: str) -> int:
        return self.index[event_id][0]

    def block_index(self, event_id: str) -> int:
        return self.index[event_id][1]

    def snap(self, cut: int) -> int:
        """Never end a prefix on an assistant `tool_use`: its `tool_result` must come along."""
        while cut < len(self.messages) and self.messages[cut - 1]["role"] == "assistant":
            cut += 1
        return cut

    def cut_after(self, event_id: str, extra_msgs: int = 0) -> int:
        """Prefix length that includes the event's message (and its tool_result if any) plus `extra_msgs` more."""
        mi = self.msg_index(event_id)
        if self.messages[mi]["role"] == "assistant":
            mi += 1
        return self.snap(min(len(self.messages), mi + 1 + extra_msgs))


def build_prefix(ls: LoadedSession, item: Item) -> list[dict[str, Any]]:
    """Materialize the exact messages sent for an item (prefix + question), with a control subset if set.

    The result is a deep copy: `run` annotates blocks in place (`cache_control`) and every item
    of a session would otherwise be annotating the same shared block objects.
    """
    msgs: list[dict[str, Any]] = json.loads(json.dumps(ls.messages[: item.cut]))
    if item.cut_blocks is not None and msgs:
        msgs[-1] = {"role": msgs[-1]["role"], "content": msgs[-1]["content"][: item.cut_blocks]}
    if item.keep is not None:
        msgs = _repair([msgs[i] for i in item.keep])
    question = {"type": "text", "text": item.question + ANSWER_PROTOCOL}
    if msgs and msgs[-1]["role"] == "user":
        msgs[-1] = {"role": "user", "content": [*msgs[-1]["content"], question]}
    else:
        msgs.append({"role": "user", "content": [question]})
    return msgs


def _repair(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Make an arbitrary subset of messages structurally valid again.

    Two passes. First drop the halves of a broken tool pair: an assistant `tool_use` whose
    `tool_result` was not kept, and a `tool_result` whose `tool_use` is no longer the message
    right before it. Only then merge adjacent same-role messages -- `tool_result` blocks are
    spliced in front, since the API rejects a user message that leads with text and answers a
    tool call afterwards.
    """
    uses = [
        {b.get("id") for b in m["content"] if b.get("type") == "tool_use"} if m["role"] == "assistant" else set()
        for m in msgs
    ]
    cleaned: list[dict[str, Any]] = []
    for i, m in enumerate(msgs):
        content = list(m["content"])
        if m["role"] == "assistant":
            nxt = msgs[i + 1] if i + 1 < len(msgs) else None
            answered = (
                {b.get("tool_use_id") for b in nxt["content"]} if nxt and nxt["role"] == "user" else set()
            )
            content = [b for b in content if b.get("type") != "tool_use" or b.get("id") in answered]
        else:
            known = uses[i - 1] if i else set()
            content = [b for b in content if b.get("type") != "tool_result" or b.get("tool_use_id") in known]
        cleaned.append({"role": m["role"], "content": content})
    out: list[dict[str, Any]] = []
    for m in cleaned:
        if not m["content"]:
            continue
        if out and out[-1]["role"] == m["role"]:
            results = [b for b in m["content"] if b.get("type") == "tool_result"]
            rest = [b for b in m["content"] if b.get("type") != "tool_result"]
            out[-1] = {"role": m["role"], "content": results + out[-1]["content"] + rest}
        else:
            out.append(m)
    if out and out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": [{"type": "text", "text": "Continue."}]})
    return out


def control_keep(ls: LoadedSession, cut: int, event_ids: list[str]) -> list[int]:
    """Message indices for the short-context control: first user message + the pair for each event id."""
    keep = {0}
    for eid in event_ids:
        mi = ls.msg_index(eid)
        keep.add(mi)
        if ls.messages[mi]["role"] == "assistant" and mi + 1 < cut:
            keep.add(mi + 1)
    return sorted(i for i in keep if i < cut)


def distance_knobs(ls: LoadedSession, from_eid: str | None, cut: int, cut_blocks: int | None = None) -> dict[str, Any]:
    if from_eid is None or from_eid not in ls.index:
        return {}
    mi = ls.msg_index(from_eid)
    return {"distance_msgs": cut - 1 - mi, "distance_chars": total_chars(ls, cut, cut_blocks) - ls.chars_before[mi]}


def total_chars(ls: LoadedSession, cut: int, cut_blocks: int | None = None) -> int:
    """Rendered size of `messages[:cut]` (`chars_before` stops *before* the last message)."""
    if cut <= 0:
        return 0
    last = ls.messages[cut - 1]
    if cut_blocks is not None:
        last = {"role": last["role"], "content": last["content"][:cut_blocks]}
    return ls.chars_before[cut - 1] + msg_chars(last)


FixGt = Callable[[Item, list[dict[str, Any]]], dict[str, Any]]
FixKnobs = Callable[[Item, list[dict[str, Any]]], dict[str, Any]]
# knobs that describe the prefix rather than the question. Inheriting any of them into a control
# would describe the *main* item's prefix, so they are dropped and the angle re-derives the ones
# it still means, against the messages the control actually sends.
PREFIX_KNOBS = ("distance_msgs", "distance_chars", "n_shell_ids", "command_collision", "gap_msgs", "answer_visible")


def with_control(
    item: Item,
    ls: LoadedSession,
    event_ids: list[str],
    from_eid: str | None = None,
    fix_gt: FixGt | None = None,
    fix_knobs: FixKnobs | None = None,
) -> Item | None:
    """The short-context twin of `item`: same question, a handful of messages.

    Nothing measured against the full prefix survives the cut unexamined -- size, distance and
    every knob in `PREFIX_KNOBS` are re-derived from the materialised control, and an angle whose
    answer *counts* something in the context (A2's "bash call #N") passes `fix_gt` to recount it,
    since the control hides most of the calls. Returns None when the control would keep the whole
    prefix: an exact duplicate of the main item measures nothing.
    """
    keep = control_keep(ls, item.cut, event_ids)
    if keep == list(range(item.cut)):
        return None
    c = Item(**{**item.to_dict(), "id": item.id + ":control", "keep": keep, "control": True})
    c.knobs = {k: v for k, v in item.knobs.items() if k not in PREFIX_KNOBS}
    c.knobs["control"] = True
    msgs = build_prefix(ls, c)
    if fix_gt is not None:
        c.gt = fix_gt(c, msgs)
    if fix_knobs is not None:
        c.knobs |= fix_knobs(c, msgs)
    c.knobs |= control_distance(ls, from_eid, msgs)
    c.total_chars = _chars_minus_question(msgs)
    return c


def control_distance(ls: LoadedSession, from_eid: str | None, msgs: list[dict[str, Any]]) -> dict[str, Any]:
    """Distance from `from_eid`'s call to the end of a materialised prefix, `{}` if it is not in it."""
    if from_eid is None or from_eid not in ls.index:
        return {}
    event = ls.session.by_id(from_eid)
    if not isinstance(event, (ToolCall, BgIssue)):
        return {}  # only a tool call has a block to measure the distance from
    tool_use_id = event.tool_use_id
    at = next(
        (
            i
            for i, m in enumerate(msgs)
            if any(b.get("type") == "tool_use" and b.get("id") == tool_use_id for b in m["content"])
        ),
        None,
    )
    if at is None:
        return {}
    return {"distance_msgs": len(msgs) - 1 - at, "distance_chars": _chars_minus_question(msgs[at:])}


def prefix_chars(ls: LoadedSession, item: Item) -> int:
    """Rendered size of an item's context, question block excluded.

    `total_chars(ls, cut)` cannot serve a control variant: its messages are a subset, possibly
    merged, so the only honest measure is the materialised prefix.
    """
    return _chars_minus_question(build_prefix(ls, item))


def _chars_minus_question(msgs: list[dict[str, Any]]) -> int:
    if not msgs:
        return 0
    head = sum(msg_chars(m) for m in msgs[:-1])
    return head + msg_chars({"role": msgs[-1]["role"], "content": msgs[-1]["content"][:-1]})


def balance(items: list[Item], variants_positive: set[str], rng: random.Random,
            cap: int | None = None) -> list[Item]:
    """Down-sample to a 50/50 split, spreading the negative half over its variants.

    The budget is `min(len(pos), len(neg))` and is handed out round-robin, each variant capped
    at what it actually has. A rare variant therefore costs only itself: with 43 positives, 15
    external orphans and 2 compact orphans the old "equal share" rule paid everyone the smaller
    count and kept 8 items, where this keeps 34.

    `cap` bounds the total number of main items kept. It is applied to the budget rather than
    to the result, so capping still yields a 50/50 split with the negative half spread over its
    variants -- trimming the finished list would instead skew whatever the shuffle happened to
    put last. A cap is how a 100-session generation stays affordable to run: the statistics stop
    improving long before the item count does.
    """
    pos = [i for i in items if i.variant in variants_positive]
    neg = [i for i in items if i.variant not in variants_positive]
    if not pos or not neg:
        return []
    neg_by_var: dict[str, list[Item]] = {}
    for i in neg:
        neg_by_var.setdefault(i.variant, []).append(i)
    budget = min(len(pos), len(neg))
    if cap is not None:
        budget = min(budget, max(1, cap // 2))
    take = dict.fromkeys(sorted(neg_by_var), 0)
    while sum(take.values()) < budget:
        room = [v for v in take if take[v] < len(neg_by_var[v])]
        if not room:
            break
        for v in room:
            if sum(take.values()) >= budget:
                break
            take[v] += 1
    chosen_neg = [i for v in take for i in rng.sample(neg_by_var[v], take[v])]
    chosen_pos = rng.sample(pos, min(len(pos), len(chosen_neg)))
    out = chosen_pos + chosen_neg
    rng.shuffle(out)
    return out
