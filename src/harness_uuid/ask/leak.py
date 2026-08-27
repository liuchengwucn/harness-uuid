"""Does a prefix already contain the answer it is supposed to be hiding?

A negative item is only worth asking while its answer is genuinely off screen, and a session is
free to put it back there by accident -- the same file read twice, the same command re-run, a
`Grep -n` hit that prints the very line a truncation cut off, a task notification quoting a
command's exit code. Every generator runs its candidates past this module before emitting them,
and `selfcheck` runs them past it again; the answer is a literal substring search over the
materialised prefix, which is both cheaper and stricter than replaying the event stream.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .common import Item, LoadedSession, build_prefix
from .facts import Fact

Msgs = list[dict[str, Any]]


def fact_needles(fact: Fact) -> list[str]:
    """Literal strings whose presence in a prefix would hand the model `fact`'s answer."""
    if fact.kind == "def_line":
        text = fact.meta.get("line_text", "")
        # both spellings the harness can print the line in: a numbered Read row, a Grep -n hit.
        # Caveat: an Edit that rewrote this line after the Read makes `line_text` stale, so a
        # later Grep hit on the *edited* text would slip past -- the fact's line number survives
        # the edit, so the item stays correctly labelled, but the leak check under-reports.
        return [f"{fact.line_no:>6}\t{text}", f":{fact.line_no}:{text}"]
    if fact.kind == "test_status":
        return [fact.meta["nodeid"]]
    # an exit code has no distinctive literal form ("0" matches anything); `visible_commands`
    # answers the question that actually matters -- was this command run, or notified about, again
    return []


def contains_needles(text: str, needles: list[str]) -> bool:
    # the haystack is JSON, so a needle has to be escaped the same way before it can match
    return any(json.dumps(n)[1:-1] in text for n in needles)


# ------------------------------------------------------------------------- command spellings

# One invocation, several spellings: the corpus caches `python -m pytest -v` while a summary or
# another call may say `pytest -v`. Comparing the raw strings would read a re-run as a different
# command and call a recovered fact lost.
RUNNERS = ("python -m ", "python3 -m ", "python ", "python3 ", "uv run ")


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _word_in(word: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text) is not None


def strip_runner(command: str) -> str:
    """`uv run python -m pytest  -v` -> `pytest -v`: whatever launched it is not the command."""
    out, stripping = _collapse(command), True
    while stripping:
        stripping = False
        for prefix in RUNNERS:
            if out.startswith(prefix):
                out, stripping = out[len(prefix) :], True
                break
    return out


def tool_name(command: str) -> str:
    """The bare program a command runs (`pytest`, `ruff`), with its runner and flags removed."""
    return strip_runner(command).split(" ", 1)[0]


def same_command(a: str, b: str) -> bool:
    return _collapse(a) == _collapse(b) or strip_runner(a) == strip_runner(b)


class CommandList(list):
    """A list of commands whose `in` test compares spellings rather than strings.

    Every caller asks the same question -- "was this command run again?" -- as `command in
    commands`. Normalising here keeps that one question answered one way, instead of leaving
    each call site to remember to strip `python -m ` first.
    """

    def __contains__(self, command: object) -> bool:
        """`in` is `same_command`, not `==`: `pytest -q` is in `["python -m pytest -q"]`."""
        return isinstance(command, str) and any(same_command(command, other) for other in self)


def text_of(msgs: Msgs) -> str:
    """A materialised prefix as one JSON blob, with the trailing question block removed."""
    if not msgs:
        return ""
    return json.dumps(msgs[:-1]) + json.dumps(msgs[-1]["content"][:-1])


def summary_mentions(fact: Fact, summary_text: str) -> bool:
    """Does the compaction summary talk about this fact's subject at all?

    Stricter than the coverage judgement, which only asks whether the summary states the right
    *value*. A summary that names the command but not its exit code invites the model to answer
    from a half-memory, and a summary that names it and gets the value wrong is summary
    hallucination -- a different failure mode, out of scope for v1. Either way the item stops
    measuring what D1 means to measure, so it is dropped rather than labelled.
    """
    if fact.kind == "exit_code":
        summary = _collapse(summary_text)
        command = fact.meta["command"]
        if _collapse(command) in summary or strip_runner(command) in summary:
            return True
        # prose does not quote a command back verbatim. The summariser writes things like
        # "every `pytest` invocation (`-v`, `-x -q tests`) aborted ... (exit code 2/1)", which
        # splits the command across the sentence -- the tool name plus an exit-code claim is as
        # close as a summary gets, and it is already close enough to taint the question.
        # Anchored for the same reason the def name is: tool names are short and ordinary, and
        # an unanchored `ls` matches "tools", "results", "files" and "calls" in any prose at all.
        tool = tool_name(command)
        return bool(tool) and _word_in(tool, summary) and "exit code" in summary.lower()
    if fact.kind == "def_line":
        # anchored: a bare substring test would drop `one` for any summary containing "done"
        return _word_in(fact.meta["name"], summary_text)
    if fact.kind == "test_status":
        nodeid = fact.meta["nodeid"]
        return nodeid in summary_text or nodeid.rsplit("::", 1)[-1] in summary_text
    return False


# ------------------------------------------------------------------ what a prefix actually shows


def prefix_text(ls: LoadedSession, item: Item) -> str:
    """`text_of` the prefix an item describes."""
    return text_of(build_prefix(ls, item))


def visible_commands(
    ls: LoadedSession, cut: int, kinds: tuple[str, ...] = ("bg", "notify", "call"), skip: str | None = None
) -> CommandList:
    """Commands of the Bash calls / background issues / task notifications inside `messages[:cut]`.

    A repeat of a command puts its exit code back on screen (as an `Exit code N` trailer, as a
    notification's `(exit code N)`, or implicitly as success), so a fact about it is no longer
    lost -- and for A2 a repeat means the notification's command text alone cannot identify the
    call that produced it.
    """
    out = CommandList()
    for e in ls.session.events:
        if e.id == skip or e.kind not in kinds or e.id not in ls.index or ls.msg_index(e.id) >= cut:
            continue
        if e.kind in ("bg", "notify"):
            out.append(e.command)
        elif e.kind == "call" and e.tool == "Bash":
            out.append(e.args["command"])
    return out


def prefix_commands(msgs: Msgs) -> CommandList:
    """Commands of every Bash `tool_use` in a materialised prefix."""
    return CommandList(
        b["input"]["command"]
        for m in msgs
        if m["role"] == "assistant"
        for b in m["content"]
        if b.get("type") == "tool_use" and b.get("name") == "Bash" and isinstance(b.get("input"), dict)
        and "command" in b["input"]
    )


def prefix_bg_issues(msgs: Msgs) -> int:
    """How many of those Bash calls were launched in the background (i.e. own a shell id)."""
    return sum(
        1
        for m in msgs
        if m["role"] == "assistant"
        for b in m["content"]
        if b.get("type") == "tool_use" and b.get("name") == "Bash" and isinstance(b.get("input"), dict)
        and b["input"].get("run_in_background")
    )
