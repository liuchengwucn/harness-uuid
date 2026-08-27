"""Machine check that an item's ground truth matches what its prefix actually contains.

Every generator is free to be clever about *which* questions it asks; this module is the one
place that refuses to trust it. It re-materialises the prefix and asserts the structural
invariants (valid Messages, question last) plus the per-angle claim the label makes -- that the
issuing call is or is not in view, that the answer's literal text is or is not on screen. `ask`
runs it over every item and aborts the whole angle on the first failure, because a silently
mislabelled item is worse than no item.
"""

from __future__ import annotations

from typing import Any

from ..render.validate import validate
from .common import ANSWER_PROTOCOL, Item, LoadedSession, build_prefix
from .leak import contains_needles, prefix_text


def check(item: Item, ls: LoadedSession) -> list[str]:
    msgs = build_prefix(ls, item)
    text = prefix_text(ls, item)
    errs: list[str] = validate(msgs)
    last = msgs[-1]["content"][-1]
    if last.get("type") != "text" or not last.get("text", "").endswith(item.question + ANSWER_PROTOCOL):
        errs.append("last block is not the question")
    if item.angle == "backref":
        errs += _backref(item, ls, msgs, text)
    elif item.angle == "truncation":
        errs += _truncation(item, text)
    return errs


def _notification_text(msgs: list[dict[str, Any]], notify: Any) -> str:
    """Just the text blocks that make up this item's `<task-notification>`."""
    return "\n".join(
        b.get("text", "")
        for m in msgs
        for b in m["content"]
        if b.get("type") == "text" and notify.tool_use_id in b.get("text", "")
    )


def _backref(item: Item, ls: LoadedSession, msgs: list[dict[str, Any]], text: str) -> list[str]:
    errs = []
    notify = ls.session.by_id(item.knobs["event_id"])
    present = any(
        b.get("type") == "tool_use" and b.get("id") == notify.tool_use_id
        for m in msgs
        if m["role"] == "assistant"
        for b in m["content"]
    )
    if item.gt["found"] and not present:
        errs.append("backref positive but issuing tool_use not in prefix")
    if item.gt["found"]:
        # the question asks about the call *before* the issuing one: its argument has to be on
        # screen, and it must not be readable straight out of the notification, or the item
        # would score copying instead of the back-reference it means to
        arg = item.gt.get("prev_arg") or ""
        if not arg:
            errs.append("backref positive without a preceding-call answer")
        elif not contains_needles(text, [arg]):
            errs.append("backref positive but the preceding call's argument is not in the prefix")
        elif arg in _notification_text(msgs, notify):
            errs.append("backref positive but the answer is quoted in the notification itself")
    if not item.gt["found"]:
        if present:
            errs.append("backref negative but issuing tool_use is in prefix")
        # the notification itself is the only place the id may occur, or the "orphan" is a lie
        if text.count(notify.tool_use_id) != 1:
            errs.append(f"backref negative: tool_use_id occurs {text.count(notify.tool_use_id)}x, want 1")
    if text.count(notify.shell_id) < 1:
        errs.append("backref: notification shell id missing from prefix")
    return errs


def _truncation(item: Item, text: str) -> list[str]:
    present = contains_needles(text, item.knobs["needles"])
    if item.gt["found"] != present:
        return [f"truncation {item.variant}: needle presence={present}, gt found={item.gt['found']}"]
    return []


