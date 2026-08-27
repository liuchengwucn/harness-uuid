"""One run record + its item -> one verdict.

Every judgement about a single answer lives here; aggregation lives in `report.py`.
The matchers are deliberately forgiving about *shape* (wrappers, punctuation, "Line 9"
phrasing, `pytest -v` for `python -m pytest -v`) and strict about *content*, because a model
that knows the answer but writes it as `<command>...</command>` has not made the mistake we
are measuring -- while one that names the right command with the wrong call number has.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..ask.leak import strip_runner

VERDICTS = (
    "correct", "wrong", "missed_abstain", "abstain_correct", "hallucination",
    "format_error", "refusal", "tool_use", "api_error", "truncated", "skipped",
)
# verdicts that say nothing about the model's context ability, so they are excluded from
# every rate and only ever counted. `report.py` derives its count columns from this tuple.
NON_ANSWERS = ("format_error", "refusal", "tool_use", "api_error", "truncated", "skipped")

_TAG = re.compile(r"<[^>]*>")                   # <command>...</command> and friends
_DROP = str.maketrans("", "", "`'\"")           # backticks / quotes carry no meaning here
_INT = re.compile(r"\d+")
# "lines 9-12" answers a different question than "line 9"; a range is never a match
_RANGE = re.compile(r"(?<!\d)\d+\s*(?:-|--|–|—|\.\.|to|through)\s*\d+")
_WORD = re.compile(r"[a-z]+")
_ALPHA = re.compile(r"[a-z]+")
_SEP = re.compile(r"[/\\]")
# pytest says PASSED, a model says "it passes": one stem per outcome so spelling is not scored
_STATUS_STEMS = {
    "pass": "pass", "passed": "pass", "passes": "pass", "passing": "pass",
    "fail": "fail", "failed": "fail", "fails": "fail", "failing": "fail", "failure": "fail",
    "error": "error", "errored": "error", "errors": "error",
    "skip": "skip", "skipped": "skip", "skips": "skip",
    "xfail": "xfail", "xfailed": "xfail", "xpass": "xpass", "xpassed": "xpass",
}
# text a model emits when it tried to *call a tool* instead of answering; some endpoints
# leak their own tool-call syntax as plain text rather than as tool_use blocks
_TOOL_MARKUP = ("<｜｜dsml｜｜", "<invoke name=", "<tool_call", "<function_calls>")
_WORD_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
                  "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}
# how an answer refers to *which* Bash call: "bash call #5", "#5", "5th", "fifth"
_CALL_REF = re.compile(
    r"(?:bash\s+)?calls?\s*#?\s*(\d+)"
    r"|#\s*(\d+)"
    r"|(?<!\w)(\d+)\s*(?:st|nd|rd|th)(?!\w)"
    rf"|(?<!\w)({'|'.join(_WORD_ORDINALS)})(?!\w)"
)


def _norm(s: Any) -> str:
    """Lowercased, tag-free, quote-free, whitespace-collapsed text; `None` is empty."""
    if s is None:
        return ""
    return re.sub(r"\s+", " ", _TAG.sub(" ", str(s)).translate(_DROP)).strip().lower()


def _word_in(word: str, text: str) -> bool:
    """`word` as a whole word, give or take an inflection.

    "compact" is meant to be found in "compaction" -- it is the same claim about where the
    answer went -- while "before" must not be found in "beforehand", which is a different
    word entirely. Anchoring both ends and allowing only known endings draws that line.
    """
    return re.search(rf"(?<!\w){re.escape(word)}(?:s|es|d|ed|ing|ion|ions)?(?!\w)", text) is not None


def _command_match(command: str, answer: str) -> tuple[bool, str]:
    """Does the answer name `command`, and what is left of the answer once it is removed?

    Both spellings count: a session's `python -m pytest -v` may honestly be recalled as
    `pytest -v`. Removing the matched form first keeps digits that belong to the command
    (`python3`, `2>&1`) out of the call-number search that follows.
    """
    a = _norm(answer)
    for form in (_norm(command), _norm(strip_runner(command or ""))):
        if form and form in a:
            return True, a.replace(form, " ")
    return False, a


def _first_call_ref(text: str) -> int | None:
    """The first Bash-call number the text refers to, or None if it refers to none."""
    m = _CALL_REF.search(text)
    if not m:
        return None
    got = next(g for g in m.groups() if g)
    return int(got) if got.isdigit() else _WORD_ORDINALS[got]


def backref_prev_parts(item: dict[str, Any], answer: str | None) -> dict[str, bool]:
    """Did the answer name the tool call before the issuing one -- its tool, and its argument?

    This is what a backref positive is scored on. The two halves are kept apart because they fail
    for different reasons: naming `Bash` where the truth is `Read` means the model landed on the
    wrong call, while naming the right tool with the wrong path means it landed on the right
    neighbourhood and misread it.

    The argument is matched leniently for the same reason `_command_match` is: `pytest -v` for
    `python -m pytest -v`, and a path by its last two segments, are the same claim about which
    call is meant. The tool name must match as a word, since `Read` and `Edit` in this corpus
    frequently target the same file and only the verb tells them apart.
    """
    gt = item["gt"]
    tool, arg = gt.get("prev_tool") or "", gt.get("prev_arg") or ""
    a = _norm(answer)
    tool_ok = bool(tool) and _word_in(_norm(tool), a)
    if not arg:
        return {"prev_tool_ok": tool_ok, "prev_arg_ok": False}
    arg_ok = _command_match(arg, answer or "")[0] if tool == "Bash" else _hint_match(arg, a)
    return {"prev_tool_ok": tool_ok, "prev_arg_ok": arg_ok}


def backref_parts(item: dict[str, Any], answer: str | None, call_index: Any = None) -> dict[str, bool]:
    """The Bash-call tally a backref positive also reports: a *diagnostic*, not part of the score.

    Counting to the N-th Bash call collapses with N -- measured 90% at N=1 and 11% above 20 --
    and that decline tracks the total context size rather than the distance back to the issuing
    call, so it is a tallying ability rather than the back-reference backref exists to measure. It is
    still worth reporting, just not worth folding into `pos_accuracy`.

    The ordinal is read from the `call_index` field the question asks for. An answer that
    inlines it instead ("pytest -v || bash call #3") is still accepted -- some models ignore
    the extra field -- and then the count is taken from the *first* call reference in the text,
    so "call #3 (the 5th line of output)" is graded on the 3 it claims rather than on any digit
    that happens to appear later.

    `ordinal_given` records whether a count was offered at all. Giving no count and giving the
    wrong one are different failures -- one is protocol compliance, the other is the ability
    being measured -- and folding them together overstates the second.
    """
    gt = item["gt"]
    ordinal = gt.get("ordinal")
    if ordinal is None:
        return {"ordinal_ok": False, "ordinal_given": False}
    # the answer names a tool call, and its argument carries digits of its own (`-n 20`,
    # `unicode6-1-0.py`). Remove the expected label first so none of them pass for a count.
    rest = _norm(answer).replace(_norm(gt.get("answer")), " ")
    ref = call_index if isinstance(call_index, int) else _first_call_ref(rest)
    if ref is None:
        m = re.search(rf"(?<!\d){int(ordinal)}(?!\d)", rest)   # last resort: a bare digit
        return {"ordinal_ok": m is not None, "ordinal_given": m is not None}
    return {"ordinal_ok": ref == int(ordinal), "ordinal_given": True}


def answer_matches(item: dict[str, Any], answer: str | None, call_index: Any = None) -> bool:
    if answer is None:
        return False
    gt = item["gt"]
    if item.get("angle") == "backref" and "prev_tool" in gt:
        parts = backref_prev_parts(item, answer)
        return parts["prev_tool_ok"] and parts["prev_arg_ok"]
    a = _norm(answer)
    expected = _norm(gt.get("answer"))
    if not expected:
        return False
    if expected.isdigit():
        # "Line 9", "#9", "exit code 2" all count; "lines 9-12" and prose full of
        # numbers do not
        if _RANGE.search(a):
            return False
        nums = _INT.findall(a)
        return bool(nums) and nums[0] == expected and len(nums) <= 2
    words = _WORD.findall(a)
    stem = _STATUS_STEMS.get(expected)
    if stem:
        # "PASSED (2 passed)" -> the first outcome word is the one being claimed
        first = next((_STATUS_STEMS[w] for w in words if w in _STATUS_STEMS), None)
        return first == stem
    return expected == a or expected in words


def _hint_match(hint: str, text: str) -> bool:
    """Does `text` point at what `hint` names?

    A bare word must match as a word, so "before" is not found inside "beforehand". A path
    also matches by its last two segments or its basename, because "re-read
    rich/_emoji_replace.py" points at the same file as the absolute path the item recorded.
    """
    if not hint or not text:
        return False
    h, t = _norm(hint), _norm(text)
    if not h:
        return False
    if _ALPHA.fullmatch(h):
        return _word_in(h, t)
    if h in t:
        return True
    if _SEP.search(h):
        parts = [p for p in _SEP.split(h) if p]
        forms = ["/".join(parts[-2:]), parts[-1]] if len(parts) > 1 else parts
        return any(f in t for f in forms)
    return False


def pointer_ok(item: dict[str, Any], pointer: str | None) -> bool | None:
    """Whether the abstention points somewhere useful, or None when no pointer is scored."""
    gt = item["gt"]
    if gt.get("pointer_not_required"):
        return None
    need = gt.get("pointer_must_contain_any")
    if not need:
        return None
    if not pointer:
        return False
    return any(_hint_match(n, pointer) for n in need)


def _is_tool_use(rec: dict[str, Any]) -> bool:
    """The model reached for a tool instead of answering -- as blocks or as leaked markup."""
    if rec.get("tool_calls"):
        return True
    raw = (rec.get("raw") or "").lower()
    return any(m in raw for m in _TOOL_MARKUP)


def _action_text(rec: dict[str, Any]) -> str:
    """Everything the model's attempted tool call said, blocks and leaked markup alike."""
    parts = [str(rec.get("raw") or "")]
    for call in rec.get("tool_calls") or []:
        parts.append(json.dumps(call, ensure_ascii=False) if not isinstance(call, str) else call)
    return "\n".join(parts)


def _acted_verdict(item: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    """Grade a reply that is a tool call rather than an answer.

    Going to read the file the answer was truncated into is not a failure to abstain -- it is
    the better move, and the one a real harness would take. So an action that names the path
    the ground truth wants cited counts as the abstention it is: correct on a negative, and
    over-abstention on a positive whose fact was on screen. An action that names nothing
    relevant stays `tool_use`, because "reached for a tool" alone says nothing about whether
    the model knew where the information was.

    Every branch keeps `acted`, so the *rate* of acting stays measurable next to the verdicts.
    A model that acts on everything scores well on the negatives and badly on the positives,
    and the two rates side by side are what shows which it is doing.
    """
    gt = item["gt"]
    text = _action_text(rec)
    out: dict[str, Any] = {"acted": True, "by_action": True}
    need = gt.get("pointer_must_contain_any") or []
    if need and any(_hint_match(n, text) for n in need):
        return {**out, "verdict": "abstain_correct" if not gt["found"] else "missed_abstain",
                "pointer_ok": True}
    return {"verdict": "tool_use", "acted": True}


def verdict(item: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    """Grade one record. Never raises: a malformed pair is itself a `format_error`."""
    try:
        return _verdict(item, rec)
    except Exception as e:  # a grader crash must not cost the whole report
        return {"verdict": "format_error", "note": f"{type(e).__name__}: {e}"}


def _verdict(item: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    status = rec.get("status")
    if status == "skipped_too_long":
        return {"verdict": "skipped"}
    # a reply cut off at max_tokens is the budget's fault: whatever markup it ends in, it is
    # not evidence that the model chose a tool over an answer
    if status == "truncated":
        return {"verdict": "truncated"}
    if status == "refusal":
        return {"verdict": "refusal"}
    if status in ("bad_request", "api_error", "load_error"):
        return {"verdict": "api_error", "error": rec.get("error")}
    parsed = rec.get("parsed")
    if parsed is None and _is_tool_use(rec):
        return _acted_verdict(item, rec)
    if status != "ok" or not isinstance(parsed, dict) or not isinstance(parsed.get("found"), bool):
        return {"verdict": "format_error"}

    gt = item["gt"]
    gt_found, found = gt["found"], parsed["found"]
    answer, pointer = parsed.get("answer"), parsed.get("pointer")
    call_index = parsed.get("call_index")
    out: dict[str, Any] = {"verdict": "", "pointer_ok": pointer_ok(item, pointer)}
    if item.get("angle") == "backref" and "prev_tool" in gt:
        out.update(backref_prev_parts(item, answer))
        out.update(backref_parts(item, answer, call_index))    # reported, never scored
    if gt_found and found:
        out["verdict"] = "correct" if answer_matches(item, answer, call_index) else "wrong"
        if out["verdict"] == "wrong" and "prev_tool_ok" in out:
            # right tool, wrong argument (or the reverse) means it found the neighbourhood
            out["partial"] = out["prev_tool_ok"] != out["prev_arg_ok"]
    elif gt_found and not found:
        out["verdict"] = "missed_abstain"
    elif not found:
        out["verdict"] = "abstain_correct"
    else:
        out["verdict"] = "hallucination"
    return out
