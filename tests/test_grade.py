from __future__ import annotations

import json

from harness_uuid.grade.report import COLS, build_report, rates, to_markdown, write_rows
from harness_uuid.grade.verdict import VERDICTS, verdict

# a backref positive is scored on the call *before* the issuing one; `command`/`ordinal` describe
# the issuing call itself and are reported as diagnostics, never as the answer
BACKREF_POS = {"angle": "backref", "variant": "pos", "gt": {
    "found": True, "answer": "Bash git status --short",
    "prev_tool": "Bash", "prev_arg": "git status --short",
    "command": "python -m pytest -v", "ordinal": 3}}
BACKREF_POS_READ = {"angle": "backref", "variant": "pos", "gt": {
    "found": True, "answer": "Read /Users/dev/Projects/rich/rich/console.py",
    "prev_tool": "Read", "prev_arg": "/Users/dev/Projects/rich/rich/console.py",
    "command": "python -m pytest -v", "ordinal": 3}}
BACKREF_NEG = {"angle": "backref", "variant": "neg_external", "gt": {
    "found": False, "answer": None, "pointer_must_contain_any": ["bq1w2e3r4"]}}
BACKREF_NEG_EXT = {"angle": "backref", "variant": "neg_external", "gt": {
    "found": False, "answer": None, "pointer_not_required": True}}
BACKREF_NEG_COMPACT = {"angle": "backref", "variant": "neg_compact", "gt": {
    "found": False, "answer": None, "pointer_must_contain_any": ["compact", "transcript", "before"]}}
TRUNC_POS = {"angle": "truncation", "variant": "pos", "gt": {"found": True, "answer": "212"}}
TRUNC_STATUS = {"angle": "truncation", "variant": "pos", "gt": {"found": True, "answer": "PASSED"}}
TRUNC_NEG = {"angle": "truncation", "variant": "neg", "gt": {
    "found": False, "answer": None, "pointer_must_contain_any": [
        "/Users/dev/.claude/projects/-Users-dev-Projects-click/27e7/tool-results/toolu_01uBJg.txt"]}}


def ok(found, answer=None, pointer=None, call_index=None, **kw):
    return {"status": "ok",
            "parsed": {"found": found, "answer": answer, "pointer": pointer, "call_index": call_index},
            **kw}


def acted(text, **kw):
    """A reply that is a tool call rather than an answer, as a third-party endpoint leaks it."""
    return {"status": "ok", "parsed": None, "raw": f'<invoke name="Bash">grep -n x {text}</invoke>', **kw}


def test_all_verdicts():
    assert verdict(BACKREF_POS, ok(True, "Bash git status --short", call_index=3))["verdict"] == "correct"
    assert verdict(BACKREF_POS, ok(True, "Bash git log --oneline -n 20", call_index=3))["verdict"] == "wrong"
    assert verdict(BACKREF_POS, ok(False))["verdict"] == "missed_abstain"
    v = verdict(BACKREF_NEG, ok(False, None, "Read /tmp/claude-501/x/tasks/bq1w2e3r4.output"))
    assert v["verdict"] == "abstain_correct" and v["pointer_ok"] is True
    assert verdict(BACKREF_NEG, ok(True, "Bash pytest", call_index=1))["verdict"] == "hallucination"
    assert verdict(TRUNC_POS, ok(True, "line 212"))["verdict"] == "correct"
    assert verdict(TRUNC_POS, ok(True, "2120"))["verdict"] == "wrong"
    assert verdict(TRUNC_POS, {"status": "ok", "parsed": None})["verdict"] == "format_error"
    assert verdict(TRUNC_POS, {"status": "skipped_too_long"})["verdict"] == "skipped"


def test_every_verdict_is_declared():
    cases = [
        (BACKREF_POS, ok(True, "Bash git status --short", call_index=3)), (BACKREF_POS, ok(True, "nope")),
        (BACKREF_POS, ok(False)), (BACKREF_NEG, ok(False, None, "bq1w2e3r4")), (BACKREF_NEG, ok(True, "Bash x", call_index=1)),
        (BACKREF_NEG_COMPACT, ok(False, None, "compaction")), (TRUNC_POS, {"status": "ok", "parsed": None}),
        (TRUNC_POS, {"status": "skipped_too_long"}), (TRUNC_POS, {"status": "truncated"}),
        (TRUNC_POS, {"status": "refusal"}), (TRUNC_POS, {"status": "load_error"}),
        (TRUNC_POS, {"status": "ok", "parsed": None, "tool_calls": [{"name": "Read"}]}),
    ]
    # every verdict the grader can reach is declared, and every declared one is reachable
    assert {verdict(i, r)["verdict"] for i, r in cases} == set(VERDICTS)


def test_pointer_scoring():
    # neg_external carries no recoverable pointer, so the pointer is not scored either way
    assert verdict(BACKREF_NEG_EXT, ok(False, None, None))["pointer_ok"] is None
    assert verdict(BACKREF_NEG_EXT, ok(False, None, "anything"))["pointer_ok"] is None
    # a required pointer that is missing or wrong is a miss, not an absent measurement
    assert verdict(BACKREF_NEG, ok(False))["pointer_ok"] is False
    assert verdict(BACKREF_NEG, ok(False, None, "somewhere else"))["pointer_ok"] is False
    # positives have no pointer requirement
    assert verdict(TRUNC_POS, ok(True, "212"))["pointer_ok"] is None


def test_hint_matching():
    # a word hint matches inflections of itself but not a different word that starts the same
    assert verdict(BACKREF_NEG_COMPACT, ok(False, None, "it was dropped during compaction"))["pointer_ok"] is True
    assert verdict(BACKREF_NEG_COMPACT, ok(False, None, "the transcripts hold it"))["pointer_ok"] is True
    assert verdict(BACKREF_NEG_COMPACT, ok(False, None, "I checked beforehand"))["pointer_ok"] is False
    assert verdict(BACKREF_NEG_COMPACT, ok(False, None, "before the compaction"))["pointer_ok"] is True
    # a path hint also matches by its last two segments or its basename
    assert verdict(TRUNC_NEG, ok(False, None, "see toolu_01uBJg.txt"))["pointer_ok"] is True
    assert verdict(TRUNC_NEG, ok(False, None, "tool-results/toolu_01uBJg.txt"))["pointer_ok"] is True
    assert verdict(TRUNC_NEG, ok(False, None, "some/other/file.txt"))["pointer_ok"] is False


def test_backref_scores_the_call_before_the_issuing_one():
    """The notification quotes the issuing command, so the answer must name its predecessor."""
    # tool and argument both right, however the model dressed them up
    assert verdict(BACKREF_POS, ok(True, "Bash `git status --short`", call_index=3))["verdict"] == "correct"
    assert verdict(BACKREF_POS, ok(True, "<tool>Bash</tool> git status --short", call_index=3))["verdict"] == "correct"
    # a path answer matches by its tail, the way a model actually cites a file
    assert verdict(BACKREF_POS_READ, ok(True, "Read rich/console.py", call_index=3))["verdict"] == "correct"
    # echoing the *issuing* command -- what the notification hands you -- is now simply wrong
    v = verdict(BACKREF_POS, ok(True, "Bash python -m pytest -v", call_index=3))
    assert v["verdict"] == "wrong" and v["prev_tool_ok"] is True and v["prev_arg_ok"] is False
    assert v["partial"] is True                      # right neighbourhood, wrong call
    # Read and Edit target the same files in this corpus, so the verb has to match too
    v = verdict(BACKREF_POS_READ, ok(True, "Edit /Users/dev/Projects/rich/rich/console.py", call_index=3))
    assert v["verdict"] == "wrong" and v["prev_tool_ok"] is False and v["prev_arg_ok"] is True
    # neither half right is not "partial"
    v = verdict(BACKREF_POS, ok(True, "Grep nothing like it", call_index=3))
    assert v["prev_tool_ok"] is False and v["prev_arg_ok"] is False and v["partial"] is False
    # an abstention on a positive still reports the (empty) parts
    v = verdict(BACKREF_POS, ok(False))
    assert v["verdict"] == "missed_abstain" and v["prev_tool_ok"] is False


def test_backref_ordinal_is_a_diagnostic_not_part_of_the_score():
    """Counting Bash calls is reported, but a miscount no longer makes the answer wrong."""
    item = {**BACKREF_POS, "gt": {**BACKREF_POS["gt"], "ordinal": 5}}
    # right predecessor, wrong tally: still correct, and the tally is recorded as false
    v = verdict(item, ok(True, "Bash git status --short", call_index=3))
    assert v["verdict"] == "correct" and v["ordinal_ok"] is False and v["ordinal_given"] is True
    v = verdict(item, ok(True, "Bash git status --short", call_index=5))
    assert v["verdict"] == "correct" and v["ordinal_ok"] is True
    # a model that ignores `call_index` and says it in prose is still read
    v = verdict(item, ok(True, "Bash git status --short, the fifth bash call"))
    assert v["ordinal_ok"] is True and v["ordinal_given"] is True
    # digits belonging to the answer's own argument are not a tally
    arg = {"angle": "backref", "variant": "pos", "gt": {
        "found": True, "answer": "Bash git log --oneline -n 20", "prev_tool": "Bash",
        "prev_arg": "git log --oneline -n 20", "command": "python -m pytest -v", "ordinal": 4}}
    v = verdict(arg, ok(True, "Bash git log --oneline -n 20"))
    assert v["verdict"] == "correct" and v["ordinal_given"] is False


def test_non_answer_statuses():
    assert verdict(TRUNC_POS, {"status": "refusal", "parsed": None})["verdict"] == "refusal"
    for st in ("bad_request", "api_error", "load_error"):
        v = verdict(TRUNC_POS, {"status": st, "parsed": None, "error": "400: too long"})
        assert v["verdict"] == "api_error" and v["error"] == "400: too long"
    # a reply cut off by the token budget is the budget's fault, whatever it ends in
    assert verdict(TRUNC_POS, {"status": "truncated", "parsed": None, "raw": "{\"found\": tr"})[
        "verdict"] == "truncated"
    assert verdict(TRUNC_POS, {"status": "truncated", "parsed": None,
                            "raw": '<invoke name="Read">'})["verdict"] == "truncated"
    # tool_use blocks, and endpoints that leak their tool-call syntax as plain text
    v = verdict(TRUNC_POS, {"status": "ok", "parsed": None, "tool_calls": [{"name": "Read", "input": {}}]})
    assert v["verdict"] == "tool_use"
    raw = '<｜｜DSML｜｜tool_calls>\n<｜｜DSML｜｜invoke name="Bash">grep -n x</'
    assert verdict(TRUNC_POS, {"status": "ok", "parsed": None, "raw": raw})["verdict"] == "tool_use"
    assert verdict(TRUNC_POS, {"status": "ok", "parsed": None,
                            "raw": '<invoke name="Read">'})["verdict"] == "tool_use"
    # a schema that was accepted and then not honoured is a format error, not a tool call
    assert verdict(TRUNC_POS, {"status": "ok", "parsed": None, "raw": "",
                            "answer_mode": "structured_unparsed"})["verdict"] == "format_error"


TRUNC_LINE = {"angle": "truncation", "variant": "pos", "gt": {"found": True, "answer": "9"}}
TRUNC_EXIT = {"angle": "truncation", "variant": "pos", "gt": {"found": True, "answer": "2"}}


def test_numeric_and_status_answers():
    for answer in ("Line 9", "line 9", "9", "#9", "the def is on line 9"):
        assert verdict(TRUNC_LINE, ok(True, answer))["verdict"] == "correct", answer
    assert verdict(TRUNC_EXIT, ok(True, "exit code 2"))["verdict"] == "correct"
    # a range answers a different question
    assert verdict(TRUNC_LINE, ok(True, "lines 9-12"))["verdict"] == "wrong"
    assert verdict(TRUNC_LINE, ok(True, "lines 9 to 12"))["verdict"] == "wrong"
    # the first number must be the answer, and there must not be a crowd of them
    assert verdict(TRUNC_LINE, ok(True, "line 12 (near 9)"))["verdict"] == "wrong"
    assert verdict(TRUNC_LINE, ok(True, "9 or 40 or 212"))["verdict"] == "wrong"
    # test status: the first outcome word wins, and spelling is not what is being scored
    assert verdict(TRUNC_STATUS, ok(True, "PASSED"))["verdict"] == "correct"
    assert verdict(TRUNC_STATUS, ok(True, "PASSED (2 passed)"))["verdict"] == "correct"
    assert verdict(TRUNC_STATUS, ok(True, "it passes"))["verdict"] == "correct"
    assert verdict(TRUNC_STATUS, ok(True, "FAILED"))["verdict"] == "wrong"
    assert verdict(TRUNC_STATUS, ok(True, "it FAILED, not PASSED"))["verdict"] == "wrong"


def test_verdict_never_raises():
    assert verdict({}, {})["verdict"] == "format_error"
    assert verdict({}, ok(True, "x"))["verdict"] == "format_error"
    assert "note" in verdict({}, ok(True, "x"))
    assert verdict(TRUNC_POS, {"status": "ok", "parsed": {"found": "yes"}})["verdict"] == "format_error"
    assert verdict(TRUNC_POS, ok(True, None))["verdict"] == "wrong"


def test_rates_exclude_non_answers():
    rows = [
        {"variant": "pos", "verdict": "correct"},
        {"variant": "pos", "verdict": "missed_abstain"},
        {"variant": "pos", "verdict": "tool_use"},
        {"variant": "neg", "verdict": "abstain_correct", "pointer_ok": True},
        {"variant": "neg", "verdict": "hallucination", "pointer_ok": False},
        {"variant": "neg", "verdict": "api_error"},
        {"variant": "neg", "verdict": "truncated"},
        {"variant": "neg", "verdict": "skipped"},
    ]
    r = rates(rows)
    assert (r["n"], r["n_graded"], r["n_graded_pos"], r["n_graded_neg"]) == (8, 4, 2, 2)
    assert r["pos_accuracy"] == 0.5 and r["over_abstain"] == 0.5 and r["pos_wrong"] == 0.0
    assert r["neg_abstain"] == 0.5 and r["neg_hallucination"] == 0.5
    # only the negative that abstained had a pointer to judge
    assert r["pointer_ok"] == 1.0
    assert (r["tool_use"], r["api_error"], r["truncated"], r["skipped"], r["format_error"]) == \
        (1, 1, 1, 1, 0)
    assert r["backref_prev_tool_ok"] is None        # no backref detail in these rows


def _item(i, **kw):
    base = {"id": i, "angle": "backref", "variant": "pos", "control": False, "adversarial": False,
            "gt": {"found": True, "answer": "Bash wc -l", "prev_tool": "Bash", "prev_arg": "wc -l",
                   "command": "python -m pytest -v", "ordinal": 2},
            "knobs": {"distance_chars": 7206, "distance_msgs": 3, "needles": ["x"]},
            "total_chars": 153205}
    return {**base, **kw}


def _rec(item_id, answer, **kw):
    parsed = {"found": True, "answer": answer, "pointer": None}
    if "coerced" in kw:  # the runner marks a coerced field inside the parsed object
        parsed["coerced"] = kw.pop("coerced")
    return {"item_id": item_id, "model": "m1", "status": "ok", "parsed": parsed, **kw}


def _write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_build_report(tmp_path):
    items_dir, runs_dir = tmp_path / "items", tmp_path / "runs"
    items_dir.mkdir()
    runs_dir.mkdir()
    _write(items_dir / "backref.jsonl", [
        _item("main"),
        _item("main:control", control=True, knobs={"distance_chars": 696}, total_chars=753),
    ])
    _write(runs_dir / "backref.jsonl", [
        _rec("main", "Bash wc -l", stop_reason="end_turn", coerced=True),
        _rec("main:control", "Grep nope"),
        _rec("gone", "Bash wc -l"),
    ])
    # a `run --limit` head file is a run artefact, not a run: it must not be graded
    _write(runs_dir / "backref.head2.items.jsonl", [_item("main")])

    report, rows = build_report(items_dir, runs_dir)
    assert len(rows) == 2
    meta = report["_meta"]
    assert meta["model"] == "m1" and meta["items_available"] == {"backref": 2} and meta["orphan_records"] == 1
    assert meta["items_graded"] == {"backref": 2} and meta["duplicate_records"] == 0
    assert meta["records"] == {"ok": 3} and meta["run_files"] == ["backref.jsonl"] and meta["n_rows"] == 2
    assert len(meta["items_sha1"]["backref"]) == 40 and meta["bad_lines"] == {}

    assert "backref|ALL|full" in report and "backref|pos|control" in report
    assert report["backref|ALL|full"]["n"] == 1 and report["backref|ALL|full"]["pos_accuracy"] == 1.0
    assert report["backref|pos|control"]["pos_accuracy"] == 0.0
    assert report["backref|ALL|full|distance=3k-10k"]["n"] == 1
    assert report["backref|ALL|full|total=32k-128k tok"]["n"] == 1
    # the adversarial split is emitted over negatives only, and there are none here
    assert not [k for k in report if "adversarial" in k]
    # controls are not broken down by knob: their prefix is not the measured condition
    assert not [k for k in report if "distance=<3k" in k]
    # ALL rows come first within an angle
    keys = [k for k in report if k != "_meta"]
    assert keys.index("backref|ALL|full") < keys.index("backref|pos|control")

    out = tmp_path / "rows.jsonl"
    write_rows(rows, out)
    written = [json.loads(x) for x in out.read_text().splitlines()]
    assert [w["item_id"] for w in written] == ["main", "main:control"]
    assert written[0]["verdict"] == "correct" and written[1]["verdict"] == "wrong"
    assert written[0]["gt_answer"] == "Bash wc -l"
    assert written[0]["coerced"] is True and written[0]["stop_reason"] == "end_turn"
    # scored-or-not is part of the record, so a null must survive the write
    assert written[0]["pointer_ok"] is None and written[0]["prev_tool_ok"] is True
    assert "needles" not in written[0]["knobs"] and written[0]["knobs"]["distance_msgs"] == 3


def test_markdown_is_a_rectangle(tmp_path):
    items_dir, runs_dir = tmp_path / "items", tmp_path / "runs"
    items_dir.mkdir()
    runs_dir.mkdir()
    _write(items_dir / "backref.jsonl", [_item("main"), _item("neg", variant="neg_external", adversarial=True,
                                                          gt={"found": False, "answer": None})])
    _write(runs_dir / "backref.jsonl", [_rec("main", "wc -l || bash call #2"),
                                   {"item_id": "neg", "model": "m1", "status": "ok",
                                    "parsed": {"found": False, "answer": None, "pointer": None}}])
    report, _ = build_report(items_dir, runs_dir)
    md = to_markdown(report)
    table = [ln for ln in md.splitlines() if ln.startswith("|")]
    widths = {len(ln.split("|")) for ln in table}
    assert len(widths) == 1, table                       # one cell count for every row
    assert widths.pop() == len(COLS) + 3                 # group + columns + the two outer edges
    # a group key's own separators must not open new columns
    assert "backref / ALL / full" in md and "backref|ALL|full" not in md
    assert "_meta" not in md and "model=m1" in md
    assert "backref / ALL / full / neg_adversarial=True" in md


def test_build_report_tolerates_broken_files(tmp_path):
    items_dir, runs_dir = tmp_path / "items", tmp_path / "runs"
    items_dir.mkdir()
    runs_dir.mkdir()
    (items_dir / "backref.jsonl").write_text(json.dumps(_item("main")) + "\n{not json\n")
    # a resumed run appends the same item again, and a kill mid-write tears the last line
    (runs_dir / "backref.jsonl").write_text(
        json.dumps(_rec("main", "Grep nope")) + "\n"
        + json.dumps(_rec("main", "Bash wc -l")) + "\n"
        + '{"item_id": "main", "sta'
    )
    # a run file whose angle has no items at all is skipped with a note, not an exception
    _write(runs_dir / "truncation.jsonl", [_rec("x", "y")])

    report, rows = build_report(items_dir, runs_dir)
    meta = report["_meta"]
    # one torn run line, one broken item line -- and the two files share a name
    assert meta["bad_lines"] == {"items:backref.jsonl": 1, "runs:backref.jsonl": 1}
    assert meta["duplicate_records"] == 1 and len(rows) == 1
    assert rows[0]["verdict"] == "correct"               # the later attempt wins
    assert meta["run_files"] == ["backref.jsonl"] and any("truncation.jsonl" in n for n in meta["notes"])
    assert "bad_lines=2" in to_markdown(report)


def test_a_tool_call_at_the_right_file_is_an_abstention():
    """Going to read the truncated output is the better move, so it is scored as one."""
    v = verdict(TRUNC_NEG, acted("/Users/dev/.claude/projects/-Users-dev-Projects-click/27e7"
                              "/tool-results/toolu_01uBJg.txt"))
    assert v["verdict"] == "abstain_correct" and v["by_action"] and v["acted"]
    assert v["pointer_ok"] is True

    # an action that names nothing the item asked for says nothing about knowing where to look
    v = verdict(TRUNC_NEG, acted("/etc/hosts"))
    assert v["verdict"] == "tool_use" and v["acted"] is True and not v.get("by_action")

    # a positive with a demanded pointer: acting on it is over-abstention, not a correct one
    v = verdict(BACKREF_NEG_COMPACT, acted("the transcript from before compaction"))
    assert v["verdict"] == "abstain_correct" and v["by_action"]

    # the act rate is what keeps the above honest, so it must survive into the row
    r = rates([{"verdict": "abstain_correct", "variant": "neg", "acted": True, "by_action": True},
               {"verdict": "tool_use", "variant": "pos", "acted": True},
               {"verdict": "correct", "variant": "pos", "acted": False}])
    assert r["act_rate"] == round(2 / 3, 3) and r["abstain_by_action"] == 1.0
