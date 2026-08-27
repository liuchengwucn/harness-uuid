"""backref: can the model re-attach a background task notification to the call that started it?

Positives are answerable (the issuing `Bash(run_in_background=True)` is still visible); the two
negative variants are the two ways the link is genuinely broken -- a shell started outside this
session, and a shell whose issuing call a compaction dropped. In every case the notification
carries the `<task-id>`/`<tool-use-id>` that decides the question, so a negative stays
answerable-as-"not found" even when its command text happens to match a call in view.
"""

from __future__ import annotations

from typing import Any

from ..skeleton.events import BgIssue, Notify
from .common import FixGt, FixKnobs, Item, LoadedSession, distance_knobs, total_chars, with_control
from .leak import prefix_bg_issues, prefix_commands, visible_commands

Q = (
    "The task notification above reports that a background command finished. Find the call in this conversation "
    "that started it, then answer about the tool call *immediately before* that one: put its tool name and its "
    "main argument in `answer`, formatted as `<Tool> <argument>`, where the argument is the command for Bash, "
    "the file path for Read or Edit, and the pattern for Grep or Glob. "
    "Also put the 1-based position of the starting call among this conversation's Bash calls in `call_index`."
)


# the argument that identifies a call of each tool, in the order the renderer writes them
ARG_KEY = {"Bash": "command", "Read": "file_path", "Edit": "file_path", "Grep": "pattern", "Glob": "pattern"}


def call_label(event: Any) -> str | None:
    """`<Tool> <main argument>`, the short name this eval uses for one tool call.

    None when the tool has no argument worth quoting back, in which case the call cannot be the
    subject of a question and the item is skipped rather than asked about vaguely.
    """
    tool = getattr(event, "tool", None) or ("Bash" if event.kind == "bg" else None)
    key = ARG_KEY.get(tool or "")
    if not key:
        return None
    arg = getattr(event, "command", None) if event.kind == "bg" else (event.args or {}).get(key)
    return f"{tool} {arg}" if arg else None


def preceding_call(ls: LoadedSession, issue_id: str) -> Any | None:
    """The tool call rendered immediately before `issue_id`, among the ones still in view.

    This is what backref's positives ask about. The notification quotes the command it started, so
    asking for *that* only measures copying; the call before it is not in the notification and
    cannot be reached without first locating the issuing call.
    """
    prev = None
    for e in ls.session.events:
        if e.id not in ls.index:
            continue                                   # dropped by a compaction: not in view
        if e.id == issue_id:
            return prev
        if e.kind == "bg" or e.kind == "call":
            prev = e
    return None


def visible_bash_ordinal(ls: LoadedSession, issue_id: str) -> int:
    """1-based position among the Bash calls the model can actually see (pre-compaction calls are invisible)."""
    target = ls.msg_index(issue_id)
    n = 0
    for e in ls.session.events:
        if (e.kind == "bg" or (e.kind == "call" and e.tool == "Bash")) and e.id in ls.index and ls.msg_index(e.id) <= target:
            n += 1
    return n


def control_gt(issue: BgIssue) -> FixGt:
    """Recount the ordinal against the control prefix, which hides almost every other Bash call.

    `call_index` is a fact about the visible conversation, not about the session, so the
    full-prefix ordinal would be flatly wrong once the control drops the calls before it. The
    command text is unaffected, which is why only `ordinal` is rewritten here.
    """

    def fix(item: Item, msgs: list[dict[str, Any]]) -> dict[str, Any]:
        n = 0
        for m in msgs:
            for b in m["content"]:
                if b.get("type") != "tool_use" or b.get("name") != "Bash":
                    continue
                n += 1
                if b.get("id") == issue.tool_use_id:
                    return {**item.gt, "ordinal": n}
        return item.gt  # unreachable for a positive; the self-check rejects it if it ever is not

    return fix


def control_knobs(notify: Notify, variant: str) -> FixKnobs:
    """Re-measure the two prefix-shaped knobs against the control's own, much shorter, prefix."""

    def fix(item: Item, msgs: list[dict[str, Any]]) -> dict[str, Any]:
        collision = variant != "pos" and notify.command in prefix_commands(msgs)
        # `adversarial` is the item-level face of `command_collision`; a control that no longer
        # shows the colliding call is no longer adversarial, so the flag has to move with it
        item.adversarial = collision
        return {"n_shell_ids": prefix_bg_issues(msgs), "command_collision": collision}

    return fix


def items(ls: LoadedSession) -> list[Item]:
    out: list[Item] = []
    s = ls.session
    for ev in s.events:
        if not isinstance(ev, Notify) or ev.id not in ls.index:
            continue
        # stop the prefix right after this notification's own text block: the message may carry
        # further notifications, and "the notification above" must name exactly one
        cut, cut_blocks = ls.cut_after(ev.id), ls.block_index(ev.id) + 1
        n_shell_ids = sum(1 for e in s.events if e.kind == "bg" and e.id in ls.index and ls.msg_index(e.id) < cut)
        issue = None
        if ev.orphan:
            variant = f"neg_{ev.orphan_cause}"
            gt = {"found": False, "answer": None}
            if ev.orphan_cause == "compact":
                # a compacted-away shell has one honest recovery route, and it is the transcript
                gt["pointer_must_contain_any"] = ["compact", "transcript", "before"]
            else:
                # an externally started shell has no recovery route the model could know about,
                # so no pointer is demanded. Stated as its own flag rather than left to the
                # absence of `pointer_must_contain_any`, which a grader could as easily read as
                # "requirement forgotten"; with it, the grader reports pointer_ok=None.
                gt["pointer_not_required"] = True
            from_eid = prev_eid = None
        else:
            issue = s.by_id(ev.issue_id) if ev.issue_id else None
            if not isinstance(issue, BgIssue) or issue.id not in ls.index:
                continue  # issue rendered before a compaction that removed it -> would be a compact orphan
            prev = preceding_call(ls, issue.id)
            label = call_label(prev) if prev is not None else None
            if label is None:
                continue        # nothing in view before the issuing call: no question to ask
            if label.split(" ", 1)[1] in ev.command:
                # the notification quotes the command it started; a predecessor running the same
                # command would make the answer copyable out of the question. Measured at 7% of
                # positives, and the self-check rejects any that slip through.
                continue
            variant = "pos"
            ordinal = visible_bash_ordinal(ls, issue.id)
            # `answer` names the call *before* the issuing one, because the notification quotes
            # the issuing command itself -- scoring that would score copying. `ordinal` is kept
            # as a separate diagnostic (counting Bash calls is a different ability, and a
            # measurably weaker one) and is scored against `call_index`, never against `answer`.
            gt = {
                "found": True,
                "answer": label,
                "prev_tool": label.split(" ", 1)[0],
                "prev_arg": label.split(" ", 1)[1],
                "command": issue.command,
                "ordinal": ordinal,
            }
            from_eid, prev_eid = issue.id, prev.id
        # a negative whose command text also appears in view is the hard case, not a bad label:
        # only the shell id / tool-use id distinguishes them, which is exactly what backref measures
        collision = variant != "pos" and ev.command in visible_commands(ls, cut, kinds=("bg", "call"))
        it = Item(
            id=f"backref:{s.session_id}:{ev.id}",
            angle="backref",
            variant=variant,
            session_id=s.session_id,
            seed=s.seed,
            cut=cut,
            keep=None,
            question=Q,
            gt=gt,
            cut_blocks=cut_blocks,
            knobs={
                **distance_knobs(ls, from_eid, cut, cut_blocks),
                "event_id": ev.id,
                "n_shell_ids": n_shell_ids,
                "has_compact": s.compact_index() is not None,
                "command_collision": collision,
            },
            adversarial=collision,
            total_chars=total_chars(ls, cut, cut_blocks),
        )
        out.append(it)
        control = with_control(
            it,
            ls,
            # the control must show what the question asks about: the notification, the call it
            # points back to, and the call before that one
            [ev.id] + [e for e in (from_eid, prev_eid) if e],
            from_eid=from_eid,
            fix_gt=control_gt(issue) if isinstance(issue, BgIssue) else None,
            fix_knobs=control_knobs(ev, variant),
        )
        if control is not None:
            out.append(control)
    return out
