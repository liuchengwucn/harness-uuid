"""The reference checks: synthetic distributions, the item yield table, the text renderer."""

from __future__ import annotations

import json
from pathlib import Path

from harness_uuid.check.dist_report import (
    _q,
    items_summary,
    side_by_side,
    size_bucket,
    synthetic_distributions,
)
from harness_uuid.check.render_text import _clip, render_text


def _msg(role: str, *blocks: dict) -> dict:
    return {"role": role, "content": list(blocks)}


def _session(compact: bool) -> dict:
    """A tiny rendered session in the shape `gen` writes: one bash call, one notification."""
    notify = (
        "<task-notification>\n  <tool-use-id>tu-1</tool-use-id>\n  Command finished.\n</task-notification>"
    )
    messages = [
        _msg("user", {"type": "text", "text": "run the suite"}),
        _msg("assistant", {"type": "tool_use", "id": "tu-1", "name": "Bash",
                           "input": {"command": "pytest -q", "run_in_background": True}}),
        _msg("user", {"type": "tool_result", "tool_use_id": "tu-1",
                      "content": "Command running in background with ID: bash42ab"}),
        _msg("assistant", {"type": "tool_use", "id": "tu-2", "name": "Read",
                           "input": {"file_path": "/repo/x.py"}}),
        _msg("user", {"type": "tool_result", "tool_use_id": "tu-2", "content": "1  import os\n"},
             {"type": "text", "text": notify}),
    ]
    events = [{"kind": "user"}, {"kind": "bg_issue"}, {"kind": "tool_call"}, {"kind": "notify"}]
    if compact:
        events.insert(2, {"kind": "compact"})
    return {"session_id": "s", "seed": 0, "repo": "r", "events": events, "messages": messages,
            "index": {}, "chars_before": [0] * len(messages), "fact_coverage": {}, "total_chars": 100}


def _sessions_dir(tmp_path: Path) -> Path:
    d = tmp_path / "sessions"
    d.mkdir(parents=True)
    (d / "a.json").write_text(json.dumps(_session(compact=False)))
    (d / "b.json").write_text(json.dumps(_session(compact=True)))
    return d


def test_synthetic_distributions_measures_the_rendered_sessions(tmp_path):
    d = synthetic_distributions(_sessions_dir(tmp_path))

    assert d["n_sessions"] == 2
    assert d["compact_session_ratio"] == 0.5
    assert d["calls_per_session"] == {"n": 2, "values": [2, 2]}
    assert d["bg_per_1000_calls"] == 500.0                  # two bg issues over four calls
    assert d["tool_share"]["Bash"] == d["tool_share"]["Read"] == 0.5
    assert d["notify_distance_msgs"]["values"] == [3, 3]    # the notification is three messages later
    assert d["orphan_rate"] == 0.0
    for key in ("tool_transitions", "result_chars", "twin_rate", "parallel_ratio", "max_twin_per_session",
                "notify_distance_chars", "notify_no_id_share", "truncate_per_1000_reads",
                "overflow_per_1000_bash", "compact_rel_position", "n_files_skipped"):
        assert key in d


def test_synthetic_distributions_counts_unreadable_sessions_instead_of_failing(tmp_path):
    d = _sessions_dir(tmp_path)
    (d / "broken.json").write_text("{not json")
    (d / "partial.json").write_text('{"messages": []}')  # no "events" key

    out = synthetic_distributions(d)

    assert out["n_sessions"] == 2 and out["n_files_skipped"] == 2


def test_side_by_side_renders_na_when_there_is_no_calibration(tmp_path):
    syn = synthetic_distributions(_sessions_dir(tmp_path))

    text = side_by_side({}, syn)

    header, first, second = text.splitlines()[:3]
    assert header.split() == ["metric", "real", "synthetic"]
    assert first.split() == ["n_sessions", "n/a", "2"]
    assert second.split() == ["n_files_skipped", "n/a", "0"]
    assert "nan" not in text and text.count("n/a") > 10
    assert "reference only" in text.lower() or "not a gate" in text.lower()


def test_side_by_side_shows_both_columns_when_calibration_is_present(tmp_path):
    syn = synthetic_distributions(_sessions_dir(tmp_path))
    real = {"n_sessions": 9, "calls_per_session": {"n": 3, "values": [1, 5, 9]},
            "twin_rate": 0.25, "tool_share": {"Read": 0.5}}

    rows = {line.split("  ")[0].strip(): line for line in side_by_side(real, syn).splitlines()}

    assert rows["n_sessions"].split() == ["n_sessions", "9", "2"]   # a count, never 9.00e+00
    assert rows["calls_per_session p50"].split() == ["calls_per_session", "p50", "5", "2"]
    assert rows["twin_rate"].split() == ["twin_rate", "0.25", "0"]
    assert rows["tool_share Read"].split() == ["tool_share", "Read", "0.500", "0.500"]
    assert rows["tool_share Grep"].split() == ["tool_share", "Grep", "n/a", "0.000"]


def test_quantile_of_an_empty_or_missing_block_is_none():
    assert _q(None, 0.5) is None
    assert _q({}, 0.5) is None
    assert _q({"n": 0, "values": []}, 0.9) is None
    assert _q({"n": 4, "values": [1, 2, 3, 4]}, 0.5) == 3
    assert _q({"n": 4, "values": [1, 2, 3, 4]}, 0.99) == 4  # never runs off the end


def test_size_buckets_cover_every_length():
    assert size_bucket(None) == "no size"       # an item written before total_chars existed
    assert size_bucket("big") == "no size"
    assert size_bucket(0) == "<32k"
    assert size_bucket(31_999) == "<32k"
    assert size_bucket(32_000) == "32k-128k"
    assert size_bucket(127_999) == "32k-128k"
    assert size_bucket(128_000) == "128k-512k"
    assert size_bucket(512_000) == ">=512k"
    assert size_bucket(10_000_000) == ">=512k"


def _item(id_: str, variant: str, chars: int | None = 0, control: bool = False,
          session_id: str = "s", **extra) -> str:
    rec = {"id": id_, "angle": id_.split(":")[0], "variant": variant, "session_id": session_id,
           "seed": 0, "cut": 3, "keep": None, "question": "q?", "gt": {"found": True},
           "control": control, "total_chars": chars, **extra}
    return json.dumps(rec)


def test_items_summary_buckets_main_items_only(tmp_path):
    items = tmp_path / "items"
    items.mkdir()
    (items / "backref.jsonl").write_text("\n".join([
        _item("backref:s:1", "pos", 1_000),
        _item("backref:s:1:control", "pos", 900, control=True),   # a twin, not a second measurement
        _item("backref:s:2", "neg_external", 200_000),
        _item("backref:s:3", "neg_external", 900_000),
        _item("backref:s:4", "neg_compact", None),                # written before total_chars existed
        "{not json",
    ]) + "\n")

    text = items_summary(items, ("backref", "truncation"))

    rows = [line.split() for line in text.splitlines()]
    assert rows[0] == ["angle", "variant", "main", "control", "<32k", "32k-128k", "128k-512k",
                       ">=512k", "no", "size"]        # the last column header is "no size"
    assert ["backref", "neg_external", "2", "0", "0", "0", "1", "1", "0"] in rows
    assert ["backref", "pos", "1", "1", "1", "0", "0", "0", "0"] in rows   # the control is not bucketed
    assert ["backref", "neg_compact", "1", "0", "0", "0", "0", "0", "1"] in rows
    assert ["backref", "TOTAL", "4", "1", "1", "0", "1", "1", "1"] in rows
    assert "size buckets count main items only" in text
    assert "1 unparseable line(s) skipped" in text
    assert "no items file for: truncation" in text


def test_check_items_command_reads_the_configured_data_dir(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from harness_uuid.cli import app
    from harness_uuid.config import Settings

    items = tmp_path / "items"
    items.mkdir(parents=True)
    (items / "backref.jsonl").write_text(_item("backref:s:9", "pos", 40_000) + "\n")
    monkeypatch.setattr("harness_uuid.cli.get_settings", lambda: Settings(data_dir=tmp_path))

    res = CliRunner().invoke(app, ["check", "items"])

    assert res.exit_code == 0, res.output
    rows = [line.split() for line in res.output.splitlines()]
    assert ["backref", "pos", "1", "0", "0", "1", "0", "0", "0"] in rows
    assert "no items file for: truncation" in res.output


def test_check_dist_command_works_without_a_calibration_file(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from harness_uuid.cli import app
    from harness_uuid.config import Settings

    _sessions_dir(tmp_path)
    st = Settings(data_dir=tmp_path, calib_path=tmp_path / "nope.json")
    monkeypatch.setattr("harness_uuid.cli.get_settings", lambda: st)

    res = CliRunner().invoke(app, ["check", "dist"])

    assert res.exit_code == 0, res.output
    assert "n/a" in res.output and "n_sessions" in res.output


def test_check_render_text_needs_an_id_or_an_angle(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from harness_uuid.cli import app
    from harness_uuid.config import Settings

    monkeypatch.setattr("harness_uuid.cli.get_settings", lambda: Settings(data_dir=tmp_path))

    res = CliRunner().invoke(app, ["check", "render-text"])

    assert res.exit_code != 0


def _render_text_data(tmp_path) -> None:
    """One loadable session plus an items file whose first main item is not the first line."""
    from .test_ask import _write_session, bg_session

    sessions, items = tmp_path / "sessions", tmp_path / "items"
    sessions.mkdir(parents=True)
    items.mkdir(parents=True)
    _write_session(sessions, bg_session(), "synth-0")
    (items / "backref.jsonl").write_text("\n".join([
        _item("backref:synth-0:x:control", "pos", 10, control=True, session_id="synth-0"),
        _item("backref:synth-0:x", "pos", 100, session_id="synth-0"),
        _item("backref:synth-0:y", "neg_external", 100, session_id="synth-0",
              gt={"found": False, "answer": None}),
    ]) + "\n")


def test_check_render_text_indexes_main_items_of_an_angle(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from harness_uuid.cli import app
    from harness_uuid.config import Settings

    _render_text_data(tmp_path)
    monkeypatch.setattr("harness_uuid.cli.get_settings", lambda: Settings(data_dir=tmp_path))

    res = CliRunner().invoke(app, ["check", "render-text", "--angle", "backref", "--index", "1"])

    assert res.exit_code == 0, res.output
    # index 1 is the second *main* item: the control on line 1 does not consume a position
    assert "backref:synth-0:y" in res.output and "variant=neg_external" in res.output
    assert "<tool_use name=Bash>" in res.output and "===== GT =====" in res.output
    assert res.output.index("q?") < res.output.index("===== ITEM =====")  # question, then metadata


def test_check_render_text_rejects_an_index_past_the_end(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from harness_uuid.cli import app
    from harness_uuid.config import Settings

    _render_text_data(tmp_path)
    monkeypatch.setattr("harness_uuid.cli.get_settings", lambda: Settings(data_dir=tmp_path))

    res = CliRunner().invoke(app, ["check", "render-text", "--angle", "backref", "--index", "5"])

    assert res.exit_code != 0
    assert "backref has 2 main items" in res.output


def test_check_render_text_reports_an_unknown_item_id(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from harness_uuid.cli import app
    from harness_uuid.config import Settings

    _render_text_data(tmp_path)
    monkeypatch.setattr("harness_uuid.cli.get_settings", lambda: Settings(data_dir=tmp_path))

    res = CliRunner().invoke(app, ["check", "render-text", "backref:synth-0:nope"])

    assert res.exit_code != 0
    assert "not found" in res.output


# --------------------------------------------------------------------------- render_text


def _prefix() -> list[dict]:
    return [
        _msg("user", {"type": "text", "text": "find the bug"}),
        _msg("assistant", {"type": "text", "text": "Looking."},
             {"type": "tool_use", "id": "tu-1", "name": "Bash", "input": {"command": "pytest -q"}}),
        _msg("user", {"type": "tool_result", "tool_use_id": "tu-1", "is_error": True,
                      "content": [{"type": "text", "text": "boom"}]}),
        _msg("user", {"type": "tool_result", "tool_use_id": "tu-unknown", "content": "orphaned result"}),
    ]


def test_render_text_names_results_after_the_call_they_answer():
    out = render_text(_prefix())

    assert "===== [0] USER =====" in out
    assert "<tool_use name=Bash> {\"command\": \"pytest -q\"}" in out
    assert "<result name=Bash is_error=true>" in out
    assert "boom" in out                       # list-shaped content is flattened to its text
    assert "<result name=?>" in out            # a call cut away by a boundary stays visible as ?


def test_render_text_resolves_every_call_of_a_parallel_message():
    messages = [
        _msg("assistant",
             {"type": "tool_use", "id": "tu-1", "name": "Grep", "input": {"pattern": "def f"}},
             {"type": "tool_use", "id": "tu-2", "name": "Glob", "input": {"pattern": "*.py"}}),
        _msg("user",
             {"type": "tool_result", "tool_use_id": "tu-2", "content": "a.py"},
             {"type": "tool_result", "tool_use_id": "tu-1", "content": "a.py:3:def f()"}),
    ]

    out = render_text(messages)

    # results are answered out of order on purpose: each must follow its own id, not its position
    assert out.index("<result name=Glob>") < out.index("<result name=Grep>")
    assert "a.py:3:def f()" in out


def test_render_text_clips_long_blocks_unless_full():
    long = "a" * 500 + "b" * 500
    messages = [_msg("user", {"type": "text", "text": long})]

    clipped = render_text(messages, max_block=100)
    whole = render_text(messages, max_block=100, full=True)

    assert "chars elided" in clipped and len(clipped) < 400
    assert long in whole and "elided" not in whole


def test_clip_keeps_the_head_and_the_tail():
    assert _clip("abcdef", 10) == "abcdef"     # shorter than the budget: untouched
    assert _clip("abcdef", 0) == "abcdef"      # no budget at all means no clipping
    out = _clip("x" * 20 + "y" * 20, 10)
    assert out.startswith("xxxxx") and out.endswith("yyyyy") and "[30 chars elided]" in out


def test_clip_with_a_budget_of_one_keeps_nothing_of_the_block():
    # a half-budget of 0 must not slip through as s[-0:], which is the whole string
    assert _clip("abcdef", 1) == "\n… [5 chars elided] …\n"
