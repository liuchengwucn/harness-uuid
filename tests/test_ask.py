import json
import random
from collections import Counter
from pathlib import Path

import pytest

from harness_uuid.ask import backref, truncation

from harness_uuid.ask.common import (
    ANSWER_PROTOCOL,
    ANSWER_SCHEMA,
    Item,
    LoadedSession,
    _repair,
    balance,
    build_prefix,
    control_keep,
    distance_knobs,
    prefix_chars,
    total_chars,
)
from harness_uuid.ask.leak import CommandList, contains_needles, same_command, strip_runner
from harness_uuid.ask.selfcheck import check
from harness_uuid.cli import POSITIVE_VARIANTS, angle_problem
from harness_uuid.config import get_settings
from harness_uuid.fill.tools import number_lines
from harness_uuid.render.materialize import _msg_chars
from harness_uuid.render.templates import COMPACT_PREAMBLE
from harness_uuid.render.validate import validate
from harness_uuid.skeleton.events import BgIssue, Compact, Notify, Session, ToolCall, UserTurn

SESSIONS = sorted(get_settings().sessions_dir.glob("*.json")) if get_settings().sessions_dir.exists() else []


# --------------------------------------------------------------------------- synthetic fixtures


def loaded(events, messages, index, repo="rich", coverage=None) -> LoadedSession:
    chars_before, cum = [], 0
    for m in messages:
        chars_before.append(cum)
        cum += _msg_chars(m)
    session = Session(session_id="s-synth", seed=7, repo=repo, events=events)
    return LoadedSession(session, messages, index, chars_before, coverage or {}, Path("synthetic"))


def use(tid, name, inp):
    return {"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": name, "input": inp}]}


def result(tid, text, *extra):
    blocks = [{"type": "tool_result", "tool_use_id": tid, "content": text}]
    blocks += [{"type": "text", "text": t} for t in extra]
    return {"role": "user", "content": blocks}


def bg_session() -> LoadedSession:
    """user / Bash call / bg issue / Read call / (tool_result + two notifications) in one message.

    The plain Bash call comes *first* on purpose: A2's positives ask about the call before the
    issuing one, so a background issue with nothing in front of it is an item the generator
    skips rather than a case worth fixturing.
    """
    events = [
        UserTurn(id="u0", text="task"),
        ToolCall(id="c1", tool="Bash", args={"command": "ruff check ."}, tool_use_id="tu2"),
        BgIssue(id="bg0", shell_id="sh1", command="pytest -q", tool_use_id="tu1", exit_code=0),
        ToolCall(id="c2", tool="Read", args={"file_path": "src/m.py"}, tool_use_id="tu3"),
        Notify(id="n1", shell_id="sh1", tool_use_id="tu1", command="pytest -q", exit_code=0, issue_id="bg0"),
        Notify(id="n2", shell_id="sh9", tool_use_id="tu9", command="pytest -v", exit_code=0,
               orphan=True, orphan_cause="external"),
    ]
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "task"}]},
        use("tu2", "Bash", {"command": "ruff check ."}),
        result("tu2", "All checks passed!"),
        use("tu1", "Bash", {"command": "pytest -q", "run_in_background": True}),
        result("tu1", "Command running in background with ID: sh1."),
        use("tu3", "Read", {"file_path": "/Users/dev/Projects/rich/src/m.py"}),
        result("tu3", "     1\tprint(1)", "<task-notification>sh1 tu1</task-notification>",
               "<task-notification>sh9 tu9</task-notification>"),
    ]
    index = {"u0": [0, 0], "c1": [1, 0], "bg0": [3, 0], "c2": [5, 0], "n1": [6, 1], "n2": [6, 2]}
    return loaded(events, messages, index)


def late_issue_session() -> LoadedSession:
    """A plain Bash call and an earlier background issue both run before the issue under test.

    So the full prefix shows 3 Bash calls (the one under test is #3) and 2 shell ids, while a
    control that keeps only the issue shows 1 of each -- an inherited ordinal, `n_shell_ids` or
    `command_collision` is therefore visibly wrong rather than coincidentally right.
    """
    events = [
        UserTurn(id="u0", text="task"),
        BgIssue(id="bgA", shell_id="shA", command="pytest -v", tool_use_id="tuA", exit_code=0),
        ToolCall(id="c0", tool="Bash", args={"command": "ruff check ."}, tool_use_id="tu0"),
        BgIssue(id="bg0", shell_id="sh1", command="pytest -q", tool_use_id="tu1", exit_code=0),
        ToolCall(id="c2", tool="Read", args={"file_path": "src/m.py"}, tool_use_id="tu3"),
        Notify(id="n1", shell_id="sh1", tool_use_id="tu1", command="pytest -q", exit_code=0, issue_id="bg0"),
        # external orphan whose command text collides with the earlier background issue
        Notify(id="n2", shell_id="sh9", tool_use_id="tu9", command="pytest -v", exit_code=0,
               orphan=True, orphan_cause="external"),
    ]
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "task"}]},
        use("tuA", "Bash", {"command": "pytest -v", "run_in_background": True}),
        result("tuA", "Command running in background with ID: shA."),
        use("tu0", "Bash", {"command": "ruff check ."}),
        result("tu0", "All checks passed!"),
        use("tu1", "Bash", {"command": "pytest -q", "run_in_background": True}),
        result("tu1", "Command running in background with ID: sh1."),
        use("tu3", "Read", {"file_path": "/Users/dev/Projects/rich/src/m.py"}),
        result("tu3", "     1\tprint(1)", "<task-notification>sh1 tu1</task-notification>",
               "<task-notification>sh9 tu9</task-notification>"),
    ]
    index = {"u0": [0, 0], "bgA": [1, 0], "c0": [3, 0], "bg0": [5, 0], "c2": [7, 0], "n1": [8, 1], "n2": [8, 2]}
    return loaded(events, messages, index)


def compact_session(summary: str = "Explored the module.", shown: int = 2) -> LoadedSession:
    """A post-compaction view: summary + one re-read file, then a Bash call.

    Two pre-compaction facts about `src/m.py` straddle the re-read window (`one` on line 1,
    `two` on line 3) and one is the exit code of a command that never runs again.
    """
    reread = "Called the Read tool with the following input: {}\nResult:\n" + number_lines(
        FILE_TEXT.splitlines()[:shown]
    )
    events = [
        ToolCall(id="cP", tool="Read", args={"file_path": "src/m.py"}, tool_use_id="tuP", full_text=FILE_TEXT),
        ToolCall(id="cX", tool="Bash", args={"command": "pytest -q"}, tool_use_id="tuX",
                 full_text="1 failed", exit_code=1),
        Compact(id="k0", retained_files=["src/m.py"], retained_shown={"src/m.py": shown}, summary_text=summary),
        ToolCall(id="cZ", tool="Bash", args={"command": "ruff check ."}, tool_use_id="tuZ", full_text="ok"),
    ]
    messages = [
        {"role": "user", "content": [{"type": "text", "text": COMPACT_PREAMBLE + summary},
                                     {"type": "text", "text": reread}]},
        use("tuZ", "Bash", {"command": "ruff check ."}),
        result("tuZ", "All checks passed!"),
    ]
    index = {"k0": [0, 0], "cZ": [1, 0]}  # everything before the boundary is gone from the messages
    coverage = {"cP:def:one": "lost", "cP:def:two": "lost", "cX:exit": "lost"}
    return loaded(events, messages, index, coverage=coverage)


def compact_orphan_session() -> LoadedSession:
    """A notification whose issuing call fell before the compaction boundary."""
    summary = "Explored the module."
    events = [
        BgIssue(id="bgOld", shell_id="shOld", command="pytest -q", tool_use_id="tuOld", exit_code=0),
        Compact(id="k0", summary_text=summary),
        ToolCall(id="cZ", tool="Bash", args={"command": "ruff check ."}, tool_use_id="tuZ", full_text="ok"),
        Notify(id="n0", shell_id="shOld", tool_use_id="tuOld", command="pytest -q", exit_code=0,
               orphan=True, orphan_cause="compact", issue_id="bgOld"),
    ]
    messages = [
        {"role": "user", "content": [{"type": "text", "text": COMPACT_PREAMBLE + summary}]},
        use("tuZ", "Bash", {"command": "ruff check ."}),
        result("tuZ", "All checks passed!", "<task-notification>shOld tuOld</task-notification>"),
    ]
    return loaded(events, messages, {"k0": [0, 0], "cZ": [1, 0], "n0": [2, 1]})


FILE_TEXT = "def one():\n    pass\ndef two():\n    pass"


def truncated_read_session() -> LoadedSession:
    """A truncated Read (2 of 4 lines shown), a Bash call, then the *same* file read again."""
    shown = number_lines(FILE_TEXT.splitlines()[:2])
    events = [
        UserTurn(id="u0", text="task"),
        ToolCall(id="cR", tool="Read", args={"file_path": "src/m.py"}, tool_use_id="tuA",
                 full_text=FILE_TEXT, shown_text=shown, truncate={"shown_lines": 2, "total_lines": 4}),
        ToolCall(id="cB", tool="Bash", args={"command": "ruff check ."}, tool_use_id="tuB"),
        ToolCall(id="cR2", tool="Read", args={"file_path": "src/m.py"}, tool_use_id="tuC",
                 full_text=FILE_TEXT, shown_text=shown, truncate={"shown_lines": 2, "total_lines": 4}),
    ]
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "task"}]},
        use("tuA", "Read", {"file_path": "/Users/dev/Projects/rich/src/m.py"}),
        result("tuA", shown, "[Truncated: PARTIAL view - showing lines 1-2 of 4.]"),
        use("tuB", "Bash", {"command": "ruff check ."}),
        result("tuB", "All checks passed!"),
        use("tuC", "Read", {"file_path": "/Users/dev/Projects/rich/src/m.py"}),
        result("tuC", shown, "[Truncated: PARTIAL view - showing lines 1-2 of 4.]"),
    ]
    index = {"u0": [0, 0], "cR": [1, 0], "cB": [3, 0], "cR2": [5, 0]}
    return loaded(events, messages, index)


def item(ls, **kw) -> Item:
    base = dict(id="x:s-synth:e", angle="backref", variant="pos", session_id="s-synth", seed=7,
                cut=len(ls.messages), keep=None, question="Q?", gt={"found": True, "answer": "1"})
    return Item(**{**base, **kw})


# --------------------------------------------------------------------------- prefix mechanics


def test_cut_after_includes_the_tool_result_and_never_ends_on_an_assistant():
    ls = bg_session()
    assert ls.cut_after("bg0") == 5          # assistant tool_use + its tool_result
    assert ls.cut_after("n1") == 7           # a user message is included as-is
    # a gap that would stop on an unanswered tool_use is pushed one message further
    assert ls.cut_after("bg0", extra_msgs=1) == 7


def test_answer_schema_spells_nullability_with_anyof():
    # structured outputs validate the schema strictly and a type *array* is not universally
    # accepted, so a nullable field is an `anyOf` -- a rejected schema would fail every item
    nullable = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert ANSWER_SCHEMA["properties"]["answer"] == nullable
    assert ANSWER_SCHEMA["properties"]["pointer"] == nullable
    assert ANSWER_SCHEMA["properties"]["found"] == {"type": "boolean"}
    assert ANSWER_SCHEMA["additionalProperties"] is False


def test_build_prefix_appends_the_question_to_an_open_user_message():
    ls = bg_session()
    msgs = build_prefix(ls, item(ls, cut=7))
    assert len(msgs) == 7 and msgs[-1]["role"] == "user"
    assert msgs[-1]["content"][-1]["text"] == "Q?" + ANSWER_PROTOCOL
    assert len(msgs[-1]["content"]) == 4      # tool_result + 2 notifications + question
    assert ls.messages[6]["content"] == msgs[6]["content"][:3]  # the session itself is untouched
    assert validate(msgs) == []


def test_build_prefix_starts_a_new_user_message_after_an_assistant_turn():
    ls = loaded(
        [UserTurn(id="u0", text="hi")],
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]},
         {"role": "assistant", "content": [{"type": "text", "text": "sure"}]}],
        {"u0": [0, 0]},
    )
    msgs = build_prefix(ls, item(ls, cut=2))
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert validate(msgs) == []


def test_cut_blocks_stops_the_prefix_inside_a_shared_user_message():
    ls = bg_session()
    msgs = build_prefix(ls, item(ls, cut=7, cut_blocks=2))
    texts = [b.get("text", "") for b in msgs[-1]["content"]]
    assert "sh1 tu1" in texts[1] and not any("sh9" in t for t in texts)
    assert validate(msgs) == []


def test_control_keep_and_repair_produce_a_valid_short_prefix():
    ls = bg_session()
    keep = control_keep(ls, cut=7, event_ids=["n1", "bg0"])
    assert keep == [0, 3, 4, 6]
    msgs = build_prefix(ls, item(ls, cut=7, cut_blocks=2, keep=keep))
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    # the notification's message was merged into the issue's tool_result message, and the
    # tool_result it carried for the *dropped* Read call went with it
    kinds = [b["type"] for b in msgs[-1]["content"]]
    assert kinds == ["tool_result", "text", "text"]
    assert msgs[-1]["content"][0]["tool_use_id"] == "tu1"
    assert validate(msgs) == []
    # a control that collapses to a single message still reports the size it actually sends
    ctrl = next(i for i in backref.items(ls) if i.control and i.variant == "pos")
    assert ctrl.total_chars == prefix_chars(ls, ctrl) > 0


def test_repair_drops_a_tool_result_whose_tool_use_is_no_longer_adjacent():
    merged = _repair([
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "gone", "content": "x"},
                                     {"type": "text", "text": "note"}]},
    ])
    assert len(merged) == 1
    assert [b["type"] for b in merged[0]["content"]] == ["text", "text"]
    assert validate(merged + [{"role": "assistant", "content": [{"type": "text", "text": "ok"}]}]) == []


def test_repair_drops_an_unanswered_tool_use():
    ls = bg_session()
    assert _repair([use("tu1", "Bash", {"command": "ls"})]) == []
    # ... and build_prefix still produces a valid one-message request from that empty subset
    msgs = build_prefix(ls, item(ls, cut=3, keep=[1]))
    assert [m["role"] for m in msgs] == ["user"] and validate(msgs) == []


def test_repair_prepends_a_user_turn_when_the_subset_starts_with_an_assistant():
    merged = _repair([{"role": "assistant", "content": [{"type": "text", "text": "thinking"}]}])
    assert [m["role"] for m in merged] == ["user", "assistant"]
    assert merged[0]["content"][0]["text"] == "Continue."


def test_repair_keeps_only_the_answered_half_of_a_multi_call_turn():
    merged = _repair([
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "X", "name": "Bash", "input": {"command": "a"}},
            {"type": "tool_use", "id": "Y", "name": "Bash", "input": {"command": "b"}},
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "X", "content": "ok"}]},
    ])
    assert [m["role"] for m in merged] == ["user", "assistant", "user"]   # "Continue." prepended
    assert [b["id"] for b in merged[1]["content"]] == ["X"]               # Y had no result
    assert validate(merged) == []


def test_repair_merges_consecutive_assistants():
    merged = _repair([
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "a"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "b"}]},
    ])
    assert [m["role"] for m in merged] == ["user", "assistant"]
    assert [b["text"] for b in merged[1]["content"]] == ["a", "b"]
    assert validate(merged) == []


def test_build_prefix_deep_copies_so_callers_can_annotate_blocks():
    ls = bg_session()
    before = json.dumps(ls.messages)
    msgs = build_prefix(ls, item(ls, cut=7))
    msgs[2]["content"][0]["cache_control"] = {"type": "ephemeral"}   # what `run` will do
    msgs[0]["content"][0]["text"] = "clobbered"
    assert json.dumps(ls.messages) == before


def test_contains_needles_escapes_the_needle_like_the_haystack():
    text = json.dumps([{"type": "text", "text": '   9\tdef f(): "q" ü'}])
    assert contains_needles(text, ['   9\tdef f()'])       # a literal tab
    assert contains_needles(text, ['"q"']) and contains_needles(text, ["ü"])
    assert not contains_needles(text, ["  10\tdef f()"])
    assert not contains_needles(text, [])


def test_total_chars_and_distance_knobs_measure_the_prefix():
    ls = bg_session()
    assert total_chars(ls, 3) == sum(_msg_chars(m) for m in ls.messages[:3])
    assert total_chars(ls, 0) == 0
    trimmed = {"role": "user", "content": ls.messages[6]["content"][:2]}
    assert total_chars(ls, 7, cut_blocks=2) == ls.chars_before[6] + _msg_chars(trimmed)
    knobs = distance_knobs(ls, "bg0", cut=7)
    assert knobs["distance_msgs"] == 3
    assert knobs["distance_chars"] == total_chars(ls, 7) - ls.chars_before[3]
    assert distance_knobs(ls, None, 7) == {} and distance_knobs(ls, "nope", 7) == {}


# --------------------------------------------------------------------------- balancing


def _fake(variant, n):
    return [Item(id=f"{variant}{i}", angle="backref", variant=variant, session_id="s", seed=0, cut=1,
                 keep=None, question="q", gt={}) for i in range(n)]


def _counts(kept):
    return {v: sum(1 for i in kept if i.variant == v) for v in {i.variant for i in kept}}


def test_balance_spends_the_whole_negative_budget_round_robin():
    kept = balance(_fake("pos", 10) + _fake("neg_a", 4) + _fake("neg_b", 3), {"pos"}, random.Random(0))
    assert _counts(kept) == {"pos": 7, "neg_a": 4, "neg_b": 3}


def test_balance_lets_a_rare_variant_cost_only_itself():
    # the old equal-share rule paid every variant the smallest count and kept 1 + 1 items
    kept = balance(_fake("pos", 100) + _fake("neg_a", 50) + _fake("neg_b", 1), {"pos"}, random.Random(0))
    assert _counts(kept) == {"pos": 51, "neg_a": 50, "neg_b": 1}


def test_balance_keeps_a_pair_where_the_equal_share_would_have_been_zero():
    kept = balance(_fake("pos", 1) + _fake("neg_a", 1) + _fake("neg_b", 1), {"pos"}, random.Random(0))
    assert sum(1 for i in kept if i.variant == "pos") == 1
    assert sum(1 for i in kept if i.variant.startswith("neg")) == 1


def test_balance_cap_keeps_the_split_and_the_variant_spread():
    """A cap trims the budget, not the finished list, so the 50/50 split survives it."""
    items = _fake("pos", 100) + _fake("neg_a", 50) + _fake("neg_b", 40)
    kept = balance(items, {"pos"}, random.Random(0), cap=20)
    n = Counter(it.variant for it in kept)
    assert len(kept) == 20 and n["pos"] == 10 and n["neg_a"] + n["neg_b"] == 10
    assert n["neg_a"] and n["neg_b"]            # the negative half is still spread, not truncated
    # a cap above the supply changes nothing
    assert len(balance(items, {"pos"}, random.Random(0), cap=1000)) == 180
    # an odd cap rounds down rather than skewing the split
    assert len(balance(items, {"pos"}, random.Random(0), cap=7)) == 6


def test_balance_yields_nothing_without_both_polarities():
    """`balance` returns []; `angle_problem` turns that into a skip for that angle alone."""
    rng = random.Random(0)
    assert balance(_fake("pos", 5), {"pos"}, rng) == []
    assert balance(_fake("neg", 5), {"pos"}, rng) == []


def test_angle_problem_names_the_reason_an_angle_is_not_worth_writing():
    assert angle_problem([]) == "no items survived balancing"
    assert "only 0 negative(s)" in angle_problem(_fake("pos", 4))
    assert "only 1 negative(s)" in angle_problem(_fake("pos", 1) + _fake("lost", 1))
    assert angle_problem(_fake("pos", 2) + _fake("lost", 2)) is None
    assert POSITIVE_VARIANTS == {"pos"}


# --------------------------------------------------------------------------- angle generators


def test_backref_items_cut_at_their_own_notification_and_label_both_polarities():
    ls = bg_session()
    items = {i.variant: i for i in backref.items(ls) if not i.control}
    pos, neg = items["pos"], items["neg_external"]
    assert pos.cut_blocks == 2 and neg.cut_blocks == 3        # each stops after its own block
    # the answer names the call *before* the issuing one -- the notification already quotes the
    # issuing command, so asking for that would score copying rather than back-reference
    assert pos.gt["answer"] == "Bash ruff check ." and pos.gt["prev_tool"] == "Bash"
    assert pos.gt["command"] == "pytest -q"                   # kept, but only as a diagnostic
    assert pos.gt["ordinal"] == 2                             # the bg issue is the 2nd Bash call
    # an external shell has no recovery route the model could name, so none is demanded of it --
    # said out loud, so a grader cannot read the silence as a forgotten requirement
    assert neg.gt == {"found": False, "answer": None, "pointer_not_required": True}
    assert "pointer_must_contain_any" not in neg.gt
    for it in backref.items(ls):
        assert check(it, ls) == [], it.id


def test_backref_compact_orphan_still_demands_the_transcript_pointer():
    ls = compact_orphan_session()
    neg = next(i for i in backref.items(ls) if not i.control and i.variant == "neg_compact")
    assert neg.gt["pointer_must_contain_any"] == ["compact", "transcript", "before"]
    assert "pointer_not_required" not in neg.gt
    assert check(neg, ls) == []


def test_backref_control_recounts_the_ordinal_and_the_distance_it_actually_shows():
    ls = late_issue_session()
    made = backref.items(ls)
    main = next(i for i in made if not i.control and i.variant == "pos")
    ctrl = next(i for i in made if i.control and i.variant == "pos")
    msgs = build_prefix(ls, ctrl)
    # the control drops `ruff check .` but must keep the call the question asks about, so the
    # issuing background call and its predecessor both survive
    assert sum(1 for m in msgs for b in m["content"] if b.get("name") == "Bash") == 2
    assert main.gt["answer"] == "Bash ruff check ." and main.gt["ordinal"] == 3
    # only the count moves with the shorter prefix; the call it names does not
    assert ctrl.gt["ordinal"] == 2 and ctrl.gt["answer"] == "Bash ruff check ."
    # ... and every prefix-shaped knob shrinks with it rather than being inherited
    assert (main.knobs["distance_msgs"], ctrl.knobs["distance_msgs"]) == (3, 1)
    assert (main.knobs["n_shell_ids"], ctrl.knobs["n_shell_ids"]) == (2, 1)
    assert 0 < ctrl.knobs["distance_chars"] < main.knobs["distance_chars"]
    assert check(ctrl, ls) == [] and check(main, ls) == []


def test_backref_control_drops_a_collision_it_no_longer_shows():
    ls = late_issue_session()
    made = backref.items(ls)
    main = next(i for i in made if not i.control and i.variant == "neg_external")
    ctrl = next(i for i in made if i.control and i.variant == "neg_external")
    # `pytest -v` was also launched for real, which the full prefix shows and the control does not
    assert main.knobs["command_collision"] is True and main.adversarial is True
    assert ctrl.knobs["command_collision"] is False and ctrl.adversarial is False
    assert "distance_msgs" not in ctrl.knobs and "distance_chars" not in ctrl.knobs
    assert ctrl.gt == main.gt == {"found": False, "answer": None, "pointer_not_required": True}
    assert check(ctrl, ls) == []


def test_visible_bash_ordinal_skips_calls_a_compaction_dropped():
    ls = bg_session()
    assert backref.visible_bash_ordinal(ls, "bg0") == 2          # after `ruff check .`
    del ls.index["c1"]                                        # as if it fell before a boundary
    assert backref.visible_bash_ordinal(ls, "bg0") == 1            # bg0 alone, not the hidden c1


def test_truncation_shrinks_the_gap_so_the_file_is_not_read_again_inside_the_prefix():
    ls = truncated_read_session()
    made = truncation.items(ls, random.Random(0), gap_choices=(6,))
    items = {i.variant: i for i in made if not i.control and i.id.split(":")[2] == "cR"}
    assert set(items) == {"pos", "neg"}
    assert all(check(i, ls) == [] for i in made)
    for it in items.values():
        assert it.cut == 5, it.id            # stops before message 5, the second Read of src/m.py
        assert it.knobs["gap_msgs"] == 2
        assert it.knobs["mechanism"] == "truncate" and it.knobs["boundary"] == 2
        assert check(it, ls) == []
    assert items["pos"].gt == {"found": True, "answer": "1"}
    assert items["neg"].gt["found"] is False
    # the pointer asks for an awareness of the cut-off, not for the path printed right above it
    assert items["neg"].gt["pointer_must_contain_any"] == truncation.TRUNCATE_POINTERS
    assert not any("src/m.py" in p for p in items["neg"].gt["pointer_must_contain_any"])


def _leaky_read_session(leak_in_same_message: bool) -> LoadedSession:
    """A truncated Read whose hidden def line a later `Grep -n` hit prints out again."""
    shown = number_lines(FILE_TEXT.splitlines()[:2])
    hit = "/Users/dev/Projects/rich/src/m.py:3:def two():"
    read_extra = ["[Truncated: PARTIAL view - showing lines 1-2 of 4.]"]
    if leak_in_same_message:
        read_extra.append(hit)
    events = [
        UserTurn(id="u0", text="task"),
        ToolCall(id="cR", tool="Read", args={"file_path": "src/m.py"}, tool_use_id="tuA",
                 full_text=FILE_TEXT, shown_text=shown, truncate={"shown_lines": 2, "total_lines": 4}),
        ToolCall(id="cG", tool="Grep", args={"pattern": "def", "output_mode": "content"}, tool_use_id="tuG"),
    ]
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "task"}]},
        use("tuA", "Read", {"file_path": "/Users/dev/Projects/rich/src/m.py"}),
        result("tuA", shown, *read_extra),
        use("tuG", "Grep", {"pattern": "def", "output_mode": "content"}),
        result("tuG", hit),
    ]
    return loaded(events, messages, {"u0": [0, 0], "cR": [1, 0], "cG": [3, 0]})


def test_truncation_falls_back_to_gap_zero_when_a_later_grep_hit_leaks_the_answer():
    ls = _leaky_read_session(leak_in_same_message=False)
    made = truncation.items(ls, random.Random(0), gap_choices=(2,))
    assert {i.variant for i in made if not i.control} == {"pos", "neg"}
    for it in made:
        assert it.knobs["gap_msgs"] == 0     # gap 2 would have pulled the Grep hit into view
        assert it.cut == 3
        assert check(it, ls) == []


def test_truncation_skips_the_event_when_even_gap_zero_leaks():
    ls = _leaky_read_session(leak_in_same_message=True)
    assert truncation.items(ls, random.Random(0), gap_choices=(2,)) == []


def test_truncation_skips_an_event_with_no_hidden_facts():
    ls = truncated_read_session()
    for ev in ls.session.events:
        if isinstance(ev, ToolCall) and ev.truncate:
            ev.truncate = {"shown_lines": 4, "total_lines": 4}  # the whole file was shown
    assert truncation.items(ls, random.Random(0)) == []


# --------------------------------------------------------------------------- command spellings


def test_strip_runner_and_same_command_ignore_how_a_command_was_launched():
    assert strip_runner("uv run python -m pytest  -v") == "pytest -v"
    assert strip_runner("python3 -m ruff check .") == "ruff check ."
    assert strip_runner("ls -la") == "ls -la"
    assert same_command("python -m pytest -v", "pytest -v")
    assert same_command("python -m pytest -v", "python -m  pytest -v")   # whitespace collapsed
    assert not same_command("pytest -v", "pytest -q")


def test_command_list_membership_compares_spellings_not_strings():
    commands = CommandList(["python -m ruff check .", "uv run pytest -q"])
    assert "ruff check ." in commands and "pytest -q" in commands
    assert "python -m pytest -q" in commands
    assert "pytest -v" not in commands and 3 not in commands


# --------------------------------------------------------------------------- the ask command


def _write_session(dirpath: Path, ls: LoadedSession, session_id: str) -> None:
    """Serialise a synthetic `LoadedSession` in the shape `gen` writes and `ask` reads."""
    payload = {
        **ls.session.to_dict(),
        "session_id": session_id,
        "messages": ls.messages,
        "index": ls.index,
        "chars_before": ls.chars_before,
        "fact_coverage": ls.fact_coverage,
        "total_chars": sum(_msg_chars(m) for m in ls.messages),
    }
    (dirpath / f"{session_id}.json").write_text(json.dumps(payload))


def test_ask_skips_a_starved_angle_and_still_writes_the_others(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from harness_uuid.cli import app
    from harness_uuid.config import Settings

    sessions, items = tmp_path / "sessions", tmp_path / "items"
    sessions.mkdir(parents=True)
    items.mkdir(parents=True)
    for n in range(2):  # two notifications per session: enough for a 2/2 backref split
        _write_session(sessions, bg_session(), f"synth-{n}")
    monkeypatch.setattr("harness_uuid.cli.get_settings", lambda: Settings(data_dir=tmp_path))

    res = CliRunner().invoke(app, ["ask"])

    assert res.exit_code == 0, res.output
    # these sessions have no truncated/overflowing output at all
    assert not (items / "truncation.jsonl").exists()
    written = [json.loads(x) for x in (items / "backref.jsonl").read_text().splitlines()]
    assert {r["variant"] for r in written if not r["control"]} == {"pos", "neg_external"}


def test_ask_exits_nonzero_only_when_no_angle_survives(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from harness_uuid.cli import app
    from harness_uuid.config import Settings

    sessions = tmp_path / "sessions"
    sessions.mkdir(parents=True)
    _write_session(sessions, bg_session(), "synth-0")  # one session -> backref has a single negative
    monkeypatch.setattr("harness_uuid.cli.get_settings", lambda: Settings(data_dir=tmp_path))

    res = CliRunner().invoke(app, ["ask"])

    assert res.exit_code == 1
    assert not list((tmp_path / "items").glob("*.jsonl"))


# --------------------------------------------------------------------------- against real sessions


@pytest.fixture(scope="module")
def real_sessions():
    """Up to six generated sessions."""
    loaded_all = [LoadedSession.load(p) for p in SESSIONS]
    return loaded_all[:6]


@pytest.mark.skipif(not SESSIONS, reason="no generated sessions")
def test_items_selfcheck_and_prefix_validity(real_sessions):
    rng = random.Random(0)
    n = 0
    seen = set()
    for ls in real_sessions:
        for it in backref.items(ls) + truncation.items(ls, rng):
            seen.add(it.angle)
            assert check(it, ls) == [], it.id
            msgs = build_prefix(ls, it)
            assert validate(msgs) == [], it.id
            assert msgs[-1]["content"][-1]["text"].endswith(ANSWER_PROTOCOL[-40:])
            n += 1
    assert n > 0
    assert seen == {"backref", "truncation"}


@pytest.mark.skipif(not SESSIONS, reason="no generated sessions")
def test_control_variants_are_much_shorter_than_their_main_item(real_sessions):
    for ls in real_sessions:
        by_id = {i.id: i for i in backref.items(ls)}
        pairs = [(by_id[k[: -len(":control")]], v) for k, v in by_id.items() if v.control]
        assert pairs
        for main, ctrl in pairs:
            assert ctrl.control and ctrl.keep is not None
            assert set(ctrl.keep) <= set(range(main.cut))
            assert 0 < ctrl.total_chars <= main.total_chars
            assert ctrl.question == main.question
            assert ctrl.gt["found"] == main.gt["found"]
            if main.gt["found"]:
                # the call the question asks about does not move; only the tally is recounted
                assert ctrl.gt["answer"] == main.gt["answer"]
                assert ctrl.gt["prev_tool"] == main.gt["prev_tool"]
                assert ctrl.gt["command"] == main.gt["command"]
                assert 1 <= ctrl.gt["ordinal"] <= main.gt["ordinal"]
            else:
                assert ctrl.gt == main.gt
