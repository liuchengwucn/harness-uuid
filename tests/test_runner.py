"""Runner unit tests. No network: every request goes through a fake client."""

import json
import queue
import time
from types import SimpleNamespace

import anthropic
import pytest
from typer.testing import CliRunner

from harness_uuid.ask.common import ANSWER_PROTOCOL, Item
from harness_uuid.cli import _head_items, app
from harness_uuid.config import Settings, supports_effort
from harness_uuid.run.runner import (
    MAX_TOKENS,
    POLL_SECONDS,
    Runner,
    default_context_limit,
    estimate_cost,
    estimate_tokens,
    extract_json,
    parse_answer,
    summary_line,
)

ANSWER = {"found": True, "answer": "pytest -q", "pointer": None}
ANSWER_TEXT = json.dumps(ANSWER)
MESSAGES = [
    {"role": "user", "content": [{"type": "text", "text": "start the task"}]},
    {"role": "assistant", "content": [{"type": "text", "text": "running the tests"}]},
    {"role": "user", "content": [{"type": "text", "text": "the command exited with code 3"}]},
]


# --------------------------------------------------------------------------- fakes & fixtures


def error(cls, status: int) -> anthropic.APIStatusError:
    # the SDK only reads status_code/headers/request off the response, so a stub is enough
    response = SimpleNamespace(status_code=status, headers={}, request=SimpleNamespace(method="POST", url="x"))
    return cls("nope", response=response, body=None)


def bad_request() -> anthropic.BadRequestError:
    return error(anthropic.BadRequestError, 400)


def resp(text="", stop_reason="end_turn", tools=(), input_tokens=100, cache_read=0, cache_write=0):
    content = [SimpleNamespace(type="text", text=text)] if text else []
    content += [SimpleNamespace(type="tool_use", name=n, input=i) for n, i in tools]
    usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=5,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_write,
    )
    return SimpleNamespace(content=content, stop_reason=stop_reason, model="fake-model-1", usage=usage)


class _FakeMessages:
    def __init__(self, owner):
        self.owner = owner

    def create(self, **kw):
        self.owner.calls.append(kw)
        return self.owner.rule(kw)


class FakeClient:
    """`rule(kw)` either returns a fake response or raises."""

    def __init__(self, rule):
        self.rule = rule
        self.calls = []
        self.messages = _FakeMessages(self)


def item(i=0, **kw) -> Item:
    base = dict(
        id=f"i{i}", angle="backref", variant="pos", session_id="s1", seed=0, cut=3, keep=None,
        question="which command finished?", gt={}, cut_blocks=None, knobs={}, control=False,
        adversarial=False, total_chars=1000,
    )
    return Item(**{**base, **kw})


def setup(tmp_path, items, sessions=("s1",)) -> Settings:
    st = Settings(data_dir=tmp_path)
    st.sessions_dir.mkdir(parents=True, exist_ok=True)
    for sid in sessions:
        (st.sessions_dir / f"{sid}.json").write_text(json.dumps({
            "session_id": sid, "seed": 1, "repo": "rich", "events": [],
            "messages": MESSAGES, "index": {}, "chars_before": [0, 30, 60], "fact_coverage": {},
        }))
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(it.to_dict()) + "\n" for it in items))
    return st


def run_items(tmp_path, rule, items, sessions=("s1",), **kw):
    """Run `items` against a scripted client; returns (client, records, stats, runner)."""
    st = setup(tmp_path, items, sessions)
    client = FakeClient(rule)
    kw.setdefault("concurrency", 1)  # deterministic ladder accounting
    runner = Runner(st, kw.pop("model", "fake-model"), client=client, **kw)
    out = tmp_path / "out.jsonl"
    stats = runner.run_file(tmp_path / "items.jsonl", out)
    records = [json.loads(line) for line in out.read_text().splitlines()]
    return client, records, stats, runner


def only(records, item_id="i0"):
    return next(r for r in records if r["item_id"] == item_id)


def question_of(kw):
    """The question a request was asking, recovered from its last content block."""
    return kw["messages"][-1]["content"][-1]["text"].split("\n")[0]


def cached_blocks(kw):
    return [b for m in kw["messages"] for b in m["content"] if "cache_control" in b]


# --------------------------------------------------------------------------- pure helpers


def test_default_context_limit():
    assert default_context_limit("claude-sonnet-5") == 1_000_000
    assert default_context_limit("claude-haiku-4-5") == 200_000
    assert default_context_limit("claude-haiku-4-5-20251001") == 200_000
    assert default_context_limit("deepseek-v4-flash") == 128_000


@pytest.mark.parametrize(
    "model,ok",
    [("claude-opus-5", True), ("claude-sonnet-5", True), ("claude-opus-4-7", True),
     ("claude-opus-4-1", False), ("claude-sonnet-4-5", False), ("claude-haiku-4-5", False),
     ("deepseek-v4-flash", False)],
)
def test_supports_effort(model, ok):
    assert supports_effort(model) is ok


def test_estimate_tokens():
    assert estimate_tokens(3500, Settings()) == 1000


def test_estimate_cost_and_summary_line():
    stats = {"n_items": 1, "n_done_before": 0, "ok": 1, "mode_structured": 1, "input_tokens": 1_000_000,
             "output_tokens": 1_000_000, "cache_read_tokens": 1_000_000, "cache_write_tokens": 1_000_000}
    assert estimate_cost("claude-sonnet-5", stats) == pytest.approx(2 + 10 + 0.2 + 2.5)
    assert estimate_cost("deepseek-v4-flash", stats) is None
    line = summary_line("claude-sonnet-5", stats)
    assert "1 items (0 already done)" in line and "ok=1" in line
    assert "modes: structured=1" in line and "cache_read=1000000" in line and "~$14.70" in line
    assert "$" not in summary_line("deepseek-v4-flash", stats)  # no price, no guess
    # how a reply came back belongs next to the modes, not among the statuses
    assert "modes: structured=1 tool_use=1" in summary_line("deepseek-v4-flash", {**stats, "tool_use": 1})


@pytest.mark.parametrize(
    "text,expected",
    [
        (ANSWER_TEXT, ANSWER),
        (f"Here you go:\n```json\n{ANSWER_TEXT}\n```\nHope that helps.", ANSWER),
        ('{"thinking": "hm"} then {"found": false, "answer": null, "pointer": "before compaction"}',
         {"found": False, "answer": None, "pointer": "before compaction"}),
        # a model that corrects itself stands by its *last* answer
        ('{"found": true, "answer": "wrong", "pointer": null} ... actually '
         '{"found": false, "answer": null, "pointer": "before compaction"}',
         {"found": False, "answer": None, "pointer": "before compaction"}),
        ("no json at all", None),
        ('{"answer": "pytest -q"}', None),      # no boolean `found`: not an answer
        ('{"found": "yes"}', None),
    ],
)
def test_parse_answer(text, expected):
    assert parse_answer(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"found": true, "answer": 42, "pointer": null}',
         {"found": True, "answer": "42", "pointer": None, "coerced": True}),
        ('{"found": false, "answer": null, "pointer": ["a.py", "b.py"]}',
         {"found": False, "answer": None, "pointer": '["a.py", "b.py"]', "coerced": True}),
    ],
)
def test_parse_answer_coerces_non_text_fields(text, expected):
    assert parse_answer(text) == expected


def test_extract_json_returns_the_first_object_even_without_found():
    assert extract_json('prose {"answer": 1} more') == {"answer": 1}
    assert extract_json("") is None


# --------------------------------------------------------------------------- the happy path


def test_native_success(tmp_path):
    client, records, stats, runner = run_items(tmp_path, lambda kw: resp(ANSWER_TEXT, cache_read=42), [item()])
    (rec,) = records
    assert rec["status"] == "ok"
    assert rec["answer_mode"] == "structured"
    assert rec["parsed"] == ANSWER
    assert rec["raw"] == ANSWER_TEXT
    assert rec["model"] == "fake-model-1"
    assert rec["stop_reason"] == "end_turn"
    assert rec["usage"] == {"input": 100, "output": 5, "cache_read": 42, "cache_write": 0}
    assert (rec["angle"], rec["variant"], rec["control"]) == ("backref", "pos", False)
    assert stats == {"n_items": 1, "n_done_before": 0, "ok": 1, "mode_structured": 1,
                     "input_tokens": 100, "output_tokens": 5, "cache_read_tokens": 42, "cache_write_tokens": 0}
    assert runner.calls == len(client.calls) == 1

    (kw,) = client.calls
    assert kw["tool_choice"] == {"type": "none"} and kw["tools"]
    assert kw["max_tokens"] == MAX_TOKENS == 16384
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert "effort" not in kw["output_config"]  # not a claude model


def test_max_tokens_is_configurable(tmp_path):
    client, _, _, _ = run_items(tmp_path, lambda kw: resp(ANSWER_TEXT), [item()], max_tokens=99)
    assert client.calls[0]["max_tokens"] == 99


def test_question_and_cache_breakpoint(tmp_path):
    client, _, _, _ = run_items(tmp_path, lambda kw: resp(ANSWER_TEXT), [item()])
    msgs = client.calls[0]["messages"]
    question, prefix_tail = msgs[-1]["content"][-1], msgs[-1]["content"][-2]
    assert question["text"].endswith(ANSWER_PROTOCOL)
    assert "cache_control" not in question              # the volatile tail is never cached
    assert prefix_tail["cache_control"] == {"type": "ephemeral"}
    assert prefix_tail["text"] == MESSAGES[2]["content"][0]["text"]


def test_cache_breakpoint_falls_back_to_the_previous_message(tmp_path):
    # cut=2 ends on an assistant message, so the question is a new user message of its own
    client, _, _, _ = run_items(tmp_path, lambda kw: resp(ANSWER_TEXT), [item(cut=2)])
    msgs = client.calls[0]["messages"]
    assert len(msgs[-1]["content"]) == 1 and "cache_control" not in msgs[-1]["content"][0]
    assert msgs[-2]["content"][-1]["cache_control"] == {"type": "ephemeral"}


def test_control_items_are_not_cached(tmp_path):
    # a control prefix is a handful of messages: below the cacheable minimum, so marking it
    # would cost a cache write for nothing
    client, _, _, _ = run_items(tmp_path, lambda kw: resp(ANSWER_TEXT), [item(control=True)])
    assert cached_blocks(client.calls[0]) == []


@pytest.mark.parametrize("model,effort_expected", [("claude-opus-5", True), ("claude-haiku-4-5", False)])
def test_effort_only_for_models_that_accept_it(tmp_path, model, effort_expected):
    client, _, _, _ = run_items(tmp_path, lambda kw: resp(ANSWER_TEXT), [item()], model=model, effort="low")
    assert ("effort" in client.calls[0]["output_config"]) is effort_expected


def test_effort_survives_the_plain_rung(tmp_path):
    def rule(kw):
        if "format" in kw.get("output_config", {}):
            raise bad_request()
        return resp(ANSWER_TEXT)

    client, records, _, _ = run_items(
        tmp_path, rule, [item()], model="claude-opus-5", effort="low"
    )
    assert only(records)["answer_mode"] == "plain"
    assert client.calls[1]["output_config"] == {"effort": "low"}  # valid without a format


# --------------------------------------------------------------------------- the compat ladder


def _no_structured(kw):
    if "output_config" in kw:
        raise bad_request()
    return resp(f"Sure. {ANSWER_TEXT}")


def test_latch_needs_two_consecutive_rejections(tmp_path):
    client, records, stats, _ = run_items(tmp_path, _no_structured, [item(0), item(1), item(2)])
    # item 0: structured (400) + plain; item 1 tries structured once more, which latches the
    # ladder; item 2 starts plain straight away
    assert len(client.calls) == 5
    assert "output_config" in client.calls[2]      # one 400 is not yet a capability verdict
    assert "output_config" not in client.calls[4]
    assert [r["answer_mode"] for r in records] == ["plain"] * 3
    assert all(r["parsed"] == ANSWER for r in records)   # prose around the object is fine
    assert stats["mode_plain"] == 3
    assert cached_blocks(client.calls[1])                # plain still caches


def test_ladder_to_plain_no_cache(tmp_path):
    def rule(kw):
        if "output_config" in kw or cached_blocks(kw):
            raise bad_request()
        return resp(ANSWER_TEXT)

    client, records, _, _ = run_items(tmp_path, rule, [item()])
    assert len(client.calls) == 3
    assert only(records)["answer_mode"] == "plain_no_cache"
    assert cached_blocks(client.calls[2]) == []


def test_every_shape_rejected_records_bad_request(tmp_path):
    def rule(kw):
        raise bad_request()

    client, records, stats, _ = run_items(tmp_path, rule, [item()])
    assert len(client.calls) == 3
    assert only(records)["status"] == "bad_request"
    assert only(records)["error"].startswith("plain_no_cache: ")
    assert stats["bad_request"] == 1


def test_structured_but_unparseable_is_not_retried(tmp_path):
    client, records, _, _ = run_items(tmp_path, lambda kw: resp("The command was pytest -q."), [item()])
    assert len(client.calls) == 1                     # a bad answer is a result, not an error
    rec = only(records)
    assert rec["status"] == "ok" and rec["parsed"] is None and rec["answer_mode"] == "structured_unparsed"
    assert rec["raw"] == "The command was pytest -q."


# --------------------------------------------------------------------------- awkward replies


def test_tool_use_reply_is_recorded_not_retried(tmp_path):
    reply = resp("Let me check.", stop_reason="tool_use", tools=[("Read", {"file_path": "/a.py"})])
    client, records, stats, _ = run_items(tmp_path, lambda kw: reply, [item()])
    rec = only(records)
    assert len(client.calls) == 1
    assert rec["status"] == "ok" and rec["parsed"] is None
    assert rec["tool_calls"] == [{"name": "Read", "input": {"file_path": "/a.py"}}]
    assert rec["raw"] == "Let me check."               # text blocks only
    assert stats["tool_use"] == 1


def test_refusal(tmp_path):
    _, records, _, _ = run_items(tmp_path, lambda kw: resp("I cannot help.", stop_reason="refusal"), [item()])
    assert only(records)["status"] == "refusal" and only(records)["stop_reason"] == "refusal"


def test_truncated_reply_is_its_own_status(tmp_path):
    # the budget ran out before the model got to the JSON: not the model's fault, so it is
    # neither `ok` nor a format error -- grade excludes it
    _, records, stats, _ = run_items(
        tmp_path, lambda kw: resp("Let me think about this at length", stop_reason="max_tokens"), [item()]
    )
    rec = only(records)
    assert rec["status"] == "truncated" and rec["parsed"] is None
    assert rec["answer_mode"] == "structured"          # not `structured_unparsed`
    assert stats["truncated"] == 1


def test_a_tool_call_that_ran_out_of_budget_is_not_truncated(tmp_path):
    reply = resp("", stop_reason="max_tokens", tools=[("Bash", {"command": "ls"})])
    _, records, stats, _ = run_items(tmp_path, lambda kw: reply, [item()])
    # it answered the wrong question rather than being cut off mid-answer, so it stays gradable
    assert only(records)["status"] == "ok" and only(records)["tool_calls"]
    assert stats["tool_use"] == 1 and "truncated" not in stats


def test_max_tokens_with_a_complete_answer_is_ok(tmp_path):
    _, records, _, _ = run_items(tmp_path, lambda kw: resp(ANSWER_TEXT, stop_reason="max_tokens"), [item()])
    rec = only(records)
    assert rec["status"] == "ok" and rec["stop_reason"] == "max_tokens" and rec["parsed"] == ANSWER


# --------------------------------------------------------------------------- failures never strand an item


def test_api_error_is_recorded_without_laddering(tmp_path):
    def rule(kw):
        raise error(anthropic.InternalServerError, 500)

    client, records, stats, _ = run_items(tmp_path, rule, [item()])
    assert len(client.calls) == 1
    assert only(records)["status"] == "api_error" and "500" in only(records)["error"]
    assert stats["api_error"] == 1


def test_connection_error_does_not_stop_the_batch(tmp_path):
    def rule(kw):
        if question_of(kw) == "first":
            raise anthropic.APIConnectionError(request=SimpleNamespace())
        return resp(ANSWER_TEXT)

    _, records, stats, _ = run_items(tmp_path, rule, [item(0, question="first"), item(1, question="second")])
    assert only(records, "i0")["status"] == "api_error"
    assert only(records, "i1")["status"] == "ok"
    assert stats["api_error"] == 1 and stats["ok"] == 1


def test_unexpected_exception_becomes_a_record(tmp_path):
    def rule(kw):
        raise ValueError("boom")

    _, records, stats, _ = run_items(tmp_path, rule, [item(0), item(1)])
    assert [r["status"] for r in records] == ["api_error", "api_error"]
    assert "ValueError('boom')" in only(records)["error"]
    assert stats["api_error"] == 2


def test_a_malformed_item_does_not_swallow_its_session(tmp_path):
    # `total_chars` arrives from disk, so it can be anything; the size check must not be the
    # one place in the worker that is allowed to raise
    items = [item(0, total_chars="lots"), item(1)]
    client, records, stats, _ = run_items(tmp_path, lambda kw: resp(ANSWER_TEXT), items)
    assert client.calls == []
    assert [r["status"] for r in records] == ["load_error", "load_error"]
    assert "TypeError" in only(records)["error"] and stats["load_error"] == 2


def test_unloadable_session_fails_only_its_own_items(tmp_path):
    items = [item(0, session_id="gone"), item(1, session_id="s1")]
    client, records, stats, _ = run_items(tmp_path, lambda kw: resp(ANSWER_TEXT), items)
    assert len(client.calls) == 1                       # the missing session is never asked about
    assert only(records, "i0")["status"] == "load_error"
    assert "FileNotFoundError" in only(records, "i0")["error"]
    assert only(records, "i1")["status"] == "ok"
    assert stats["load_error"] == 1 and stats["ok"] == 1


# --------------------------------------------------------------------------- budget, order & resume


def test_skips_items_that_do_not_fit(tmp_path):
    items = [item(0, total_chars=1000), item(1, total_chars=10_000_000)]
    client, records, stats, _ = run_items(tmp_path, lambda kw: resp(ANSWER_TEXT), items, context_limit=128_000)
    assert len(client.calls) == 1
    assert {r["item_id"] for r in records} == {"i0", "i1"}     # every item gets exactly one record
    assert only(records, "i1")["status"] == "skipped_too_long"
    assert only(records, "i1")["est_tokens"] == 2_857_142
    assert stats == {"n_items": 2, "n_done_before": 0, "ok": 1, "skipped_too_long": 1, "mode_structured": 1,
                     "input_tokens": 100, "output_tokens": 5, "cache_read_tokens": 0, "cache_write_tokens": 0}


def test_a_session_of_only_oversized_items_is_never_loaded(tmp_path):
    items = [item(0, session_id="gone", total_chars=10_000_000)]
    _, records, _, _ = run_items(tmp_path, lambda kw: resp(ANSWER_TEXT), items)
    assert only(records)["status"] == "skipped_too_long"       # not `load_error`


def test_items_of_a_session_are_asked_in_ascending_cut(tmp_path):
    asked = []

    def rule(kw):
        asked.append(question_of(kw))
        return resp(ANSWER_TEXT)

    items = [
        item(0, session_id="s1", cut=3, question="s1-late"), item(1, session_id="s1", cut=1, question="s1-early"),
        item(2, session_id="s2", cut=3, question="s2-late"), item(3, session_id="s2", cut=1, question="s2-early"),
    ]
    _, records, _, _ = run_items(tmp_path, rule, items, sessions=("s1", "s2"), concurrency=2)
    assert len(records) == 4
    # a longer prefix must follow the shorter one it extends, or the cache cannot match
    assert [q for q in asked if q.startswith("s1")] == ["s1-early", "s1-late"]
    assert [q for q in asked if q.startswith("s2")] == ["s2-early", "s2-late"]


def test_resume_skips_recorded_items(tmp_path):
    st = setup(tmp_path, [item(0), item(1)])
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps({"item_id": "i0", "status": "ok"}) + "\n")
    client = FakeClient(lambda kw: resp(ANSWER_TEXT))
    stats = Runner(st, "fake-model", concurrency=1, client=client).run_file(tmp_path / "items.jsonl", out)
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(client.calls) == 1
    assert [r["item_id"] for r in records] == ["i0", "i1"]
    assert stats["n_done_before"] == 1 and stats["ok"] == 1

    # a second resume asks for nothing at all
    stats = Runner(st, "fake-model", concurrency=1, client=client).run_file(tmp_path / "items.jsonl", out)
    assert len(client.calls) == 1 and stats["n_done_before"] == 2


def test_resume_re_asks_an_item_whose_record_was_cut_short(tmp_path):
    st = setup(tmp_path, [item(0), item(1)])
    out = tmp_path / "out.jsonl"
    # killed mid-write: the last line is half a record and has no newline
    out.write_text(json.dumps({"item_id": "i0", "status": "ok"}) + "\n" + '{"item_id": "i1", "sta')
    client = FakeClient(lambda kw: resp(ANSWER_TEXT))
    Runner(st, "fake-model", concurrency=1, client=client).run_file(tmp_path / "items.jsonl", out)
    lines = out.read_text().splitlines()
    assert len(client.calls) == 1
    assert len(lines) == 3 and lines[1] == '{"item_id": "i1", "sta'   # the debris is left alone
    assert json.loads(lines[2])["item_id"] == "i1"                    # ...and the item is re-asked


def test_concurrent_sessions_each_get_one_record(tmp_path):
    items = [item(i, session_id=f"s{i % 4}") for i in range(8)]
    client, records, stats, _ = run_items(
        tmp_path, lambda kw: resp(ANSWER_TEXT), items, sessions=[f"s{i}" for i in range(4)], concurrency=4
    )
    assert len(client.calls) == 8
    assert sorted(r["item_id"] for r in records) == sorted(it.id for it in items)
    assert stats["ok"] == 8


# --------------------------------------------------------------------------- aborting


def test_stop_event_halts_a_session_in_flight(tmp_path):
    """What an abort does to a worker: it finishes the item it is on and asks nothing more."""
    st = setup(tmp_path, [item(i) for i in range(5)])
    box = {}

    def rule(kw):
        if len(box["client"].calls) == 2:  # what `run_file`'s finally does, from the main thread
            box["runner"]._stop.set()
        return resp(ANSWER_TEXT)

    box["client"] = client = FakeClient(rule)
    box["runner"] = runner = Runner(st, "fake-model", concurrency=1, client=client)
    out = tmp_path / "out.jsonl"
    runner.run_file(tmp_path / "items.jsonl", out)
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(client.calls) == 2                        # stopped one item after the flag was set
    assert {r["item_id"] for r in records} == {"i0", "i1"}  # both answers were still written
    # the other three were never asked, so a resume picks them up unchanged


def test_a_record_that_lands_during_the_last_poll_is_still_written(tmp_path, monkeypatch):
    instances = []

    class _BlindQueue(queue.Queue):
        """Reports empty once while holding a record: the writer's blind spot before `break`."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.lied = False
            instances.append(self)

        def get(self, block=True, timeout=None):
            rec = super().get(block, timeout)
            if not self.lied:
                self.lied = True
                super().put(rec)          # the record stays queued, unseen by the writer
                time.sleep(POLL_SECONDS)  # long enough for the worker to finish, too
                raise queue.Empty
            return rec

    monkeypatch.setattr(queue, "Queue", _BlindQueue)
    _, records, stats, _ = run_items(tmp_path, lambda kw: resp(ANSWER_TEXT), [item()])
    assert instances and instances[0].lied      # the blind spot really was exercised
    assert len(records) == 1 and stats["ok"] == 1


def test_an_abort_keeps_every_answer_already_paid_for(tmp_path, monkeypatch):
    class _AbortingQueue(queue.Queue):
        """Interrupts the writer once, with the session's answers still queued behind it."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.aborted = False

        def get(self, block=True, timeout=None):
            if not self.aborted:
                self.aborted = True
                time.sleep(POLL_SECONDS * 2)  # let the worker fill the queue first
                raise KeyboardInterrupt
            return super().get(block, timeout)

    monkeypatch.setattr(queue, "Queue", _AbortingQueue)
    st = setup(tmp_path, [item(i) for i in range(3)])
    client = FakeClient(lambda kw: resp(ANSWER_TEXT))
    runner = Runner(st, "fake-model", concurrency=1, client=client)
    out = tmp_path / "out.jsonl"
    with pytest.raises(KeyboardInterrupt):
        runner.run_file(tmp_path / "items.jsonl", out)
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(records) == 3          # drained while the file was still open, not thrown away
    assert runner._stop.is_set()      # and the workers were told to stop


# --------------------------------------------------------------------------- cli glue


def test_head_items_keeps_a_control_that_precedes_its_main(tmp_path):
    rows = [
        {"id": "x:control", "control": True}, {"id": "x", "control": False}, {"id": "y", "control": False},
    ]
    src = tmp_path / "items.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    dest = _head_items(src, tmp_path / "head.jsonl", 1)
    assert [json.loads(line)["id"] for line in dest.read_text().splitlines()] == ["x:control", "x"]


@pytest.mark.parametrize("args", [["--limit", "0"], ["--concurrency", "0"], ["--max-tokens", "0"]])
def test_run_rejects_degenerate_options(args):
    result = CliRunner().invoke(app, ["run", *args])
    assert result.exit_code == 2  # rejected before a client is ever built
    assert "must be at least 1" in " ".join(result.output.split())  # not a parsing accident


def test_unknown_window_refuses_to_silently_drop_the_longest_items(tmp_path, monkeypatch):
    """A guessed window that is too small is not a smaller run -- it is a different, easier set."""
    from harness_uuid import cli as cli_mod
    from harness_uuid.run.runner import COMPAT_LIMIT, oversize_share

    st = Settings(data_dir=tmp_path)
    st.items_dir.mkdir(parents=True, exist_ok=True)
    # 2 of 3 items sit above the guessed 128k-token ceiling
    items = [item(i, total_chars=chars) for i, chars in enumerate((10_000, 900_000, 900_000))]
    (st.items_dir / "backref.jsonl").write_text("".join(json.dumps(it.to_dict()) + "\n" for it in items))
    monkeypatch.setattr(cli_mod, "get_settings", lambda: st)
    assert oversize_share(items, COMPAT_LIMIT, st) == (2, 3)

    result = CliRunner().invoke(app, ["run", "--model", "some-unknown-model", "--angle", "backref"])
    assert result.exit_code == 2
    out = " ".join(result.output.split())
    assert "context window" in out and "--context-limit" in out and "2 of 3" in out

    # a known model is never guarded, and neither is an explicitly stated window
    result = CliRunner().invoke(app, ["run", "--model", "claude-sonnet-5", "--angle", "backref"])
    assert "--context-limit" not in " ".join(result.output.split())
