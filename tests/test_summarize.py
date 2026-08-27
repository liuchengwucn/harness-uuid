"""Summarizer unit tests. No network: every request goes through a fake client."""

import json
from types import SimpleNamespace

import anthropic
import pytest

from harness_uuid.config import Settings
from harness_uuid.render import summarize as S
from harness_uuid.render.summarize import (
    MAX_SUMMARY_TOKENS,
    SUMMARY_PROMPT,
    SUMMARY_TOKENS,
    LLMSummarizer,
    _append_prompt,
    _chunks,
    _id_labels,
    _merge_votes,
    _parse_ids,
    _parse_prose_verdicts,
    _textify,
    cache_key,
    empty_strata,
    judgement_key,
    sample_facts,
)
from harness_uuid.skeleton.events import Compact, Session, ToolCall

SUMMARY_TEXT = "1. Primary Request and Intent:\nDo the thing.\n9. Optional Next Step:\nNone."
HISTORY = [{"role": "user", "content": [{"type": "text", "text": "look into the timeouts"}]}]


def session(seed: int = 7) -> Session:
    return Session(session_id="sess-1", seed=seed, repo="rich", events=[])


def settings(tmp_path, summary_model="claude-sonnet-5", verify_model="claude-haiku-4-5") -> Settings:
    return Settings(data_dir=tmp_path, summary_model=summary_model, verify_model=verify_model)


def bad_request() -> anthropic.BadRequestError:
    # the SDK only reads status_code/headers/request off the response, so a stub is enough
    # (its httpx is vendored under another name, which a test should not reach into)
    response = SimpleNamespace(status_code=400, headers={}, request=SimpleNamespace(method="POST", url="x"))
    return anthropic.BadRequestError("bad shape", response=response, body=None)


def resp(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop_reason)


class _Ctx:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


class FakeMessages:
    def __init__(self, owner):
        self.owner = owner

    def create(self, **kw):
        self.owner.log.append(("create", kw))
        return self.owner.rule(kw, False)

    def stream(self, **kw):
        self.owner.log.append(("stream", kw))
        return _Ctx(self.owner.rule(kw, True))


class FakeClient:
    """`rule(kw, streaming)` either returns a fake response or raises."""

    def __init__(self, rule):
        self.rule, self.log = rule, []
        self.messages = FakeMessages(self)

    def kinds(self):
        return [k for k, _ in self.log]


def summarizer(tmp_path, rule, **models) -> LLMSummarizer:
    return LLMSummarizer(settings(tmp_path, **models), client=FakeClient(rule))


# --------------------------------------------------------------------------- request shape ladder


def test_summary_ladder_degrades_on_a_shape_rejection_without_disabling_streaming(tmp_path):
    def rule(kw, streaming):
        if "tool_choice" in kw:
            raise bad_request()
        return resp(SUMMARY_TEXT)

    s = summarizer(tmp_path, rule)
    text, mode = s._summary(session(), HISTORY)
    assert (text, mode) == (SUMMARY_TEXT, "no_tool_choice")
    # the non-streaming retry failed the same way, so streaming was never the problem (I1)
    assert s._stream is True
    assert s.client.kinds() == ["stream", "create", "stream"]


def test_streaming_latch_flips_only_when_the_same_request_works_unstreamed(tmp_path):
    def rule(kw, streaming):
        if streaming:
            raise bad_request()
        return resp(SUMMARY_TEXT)

    s = summarizer(tmp_path, rule)
    assert s._summary(session(), HISTORY) == (SUMMARY_TEXT, "native")
    assert s._stream is False
    assert s.client.kinds() == ["stream", "create"]


@pytest.mark.parametrize("first", [resp(""), resp(SUMMARY_TEXT, "max_tokens"), resp("here is a tool call")])
def test_unusable_summary_is_a_failed_rung_not_a_crash(tmp_path, first):
    def rule(kw, streaming):
        return first if "tool_choice" in kw else resp(SUMMARY_TEXT)

    s = summarizer(tmp_path, rule)
    assert s._summary(session(), HISTORY) == (SUMMARY_TEXT, "no_tool_choice")


def test_a_truncated_summary_buys_one_bigger_budget_before_degrading(tmp_path):
    def rule(kw, streaming):
        # a long conversation needs a long summary: with room, the same rung finishes it
        return resp(SUMMARY_TEXT) if kw["max_tokens"] > SUMMARY_TOKENS else resp(SUMMARY_TEXT, "max_tokens")

    s = summarizer(tmp_path, rule)
    assert s._summary(session(), HISTORY) == (SUMMARY_TEXT, "native")  # same shape, more room
    assert [kw["max_tokens"] for _, kw in s.client.log] == [SUMMARY_TOKENS, MAX_SUMMARY_TOKENS]


def test_a_summary_truncated_even_with_room_falls_to_the_next_rung(tmp_path):
    def rule(kw, streaming):
        return resp(SUMMARY_TEXT, "max_tokens") if "tool_choice" in kw else resp(SUMMARY_TEXT)

    s = summarizer(tmp_path, rule)
    assert s._summary(session(), HISTORY) == (SUMMARY_TEXT, "no_tool_choice")
    # the budget is doubled once per rung, never twice
    assert [kw["max_tokens"] for _, kw in s.client.log] == [SUMMARY_TOKENS, MAX_SUMMARY_TOKENS, SUMMARY_TOKENS]


def test_refusal_is_fatal_and_exhausting_the_ladder_raises(tmp_path):
    s = summarizer(tmp_path, lambda kw, streaming: resp("no", "refusal"))
    with pytest.raises(RuntimeError, match="refused"):
        s._summary(session(), HISTORY)
    s2 = summarizer(tmp_path, lambda kw, streaming: resp("not a summary at all"))
    with pytest.raises(RuntimeError, match="no usable summary"):
        s2._summary(session(), HISTORY)


def test_summary_request_does_not_mutate_the_renderers_messages(tmp_path):
    s = summarizer(tmp_path, lambda kw, streaming: resp(SUMMARY_TEXT))
    s._summary(session(), HISTORY)
    assert HISTORY == [{"role": "user", "content": [{"type": "text", "text": "look into the timeouts"}]}]
    sent = s.client.log[0][1]["messages"]
    assert sent[-1]["content"][-1]["text"] == SUMMARY_PROMPT


# --------------------------------------------------------------------------- votes


def _is_structured(kw) -> bool:
    return "format" in kw.get("output_config", {})


def test_unparseable_schema_reply_retries_plain_for_that_chunk_without_latching(tmp_path):
    def rule(kw, streaming):
        return resp("I cannot tell from this.") if _is_structured(kw) else resp('{"answerable": ["a"]}')

    s = summarizer(tmp_path, rule)
    assert s._vote_once("claude-sonnet-5", session(), "q", {"a", "b"}) == {"a": True, "b": False}
    assert s._vote_plain is False  # one bad reply is not a capability verdict (I2)
    assert s.calls == 2


def test_prose_verdicts_are_salvaged_instead_of_paying_for_a_second_answer(tmp_path):
    prose = "- b00002:exit: Yes — the summary states it failed with exit code 2.\n- b00008:exit: No — not mentioned."
    s = summarizer(tmp_path, lambda kw, streaming: resp(prose))
    assert s._vote_once("claude-sonnet-5", session(), "q", {"b00002:exit", "b00008:exit"}) == {
        "b00002:exit": True,
        "b00008:exit": False,
    }
    assert s.calls == 1 and "prose" in s._vote_modes


def test_rejected_schema_latches_plain_mode(tmp_path):
    def rule(kw, streaming):
        if _is_structured(kw):
            raise bad_request()
        return resp('{"answerable": []}')

    s = summarizer(tmp_path, rule)
    assert s._vote_once("claude-sonnet-5", session(), "q", {"a"}) == {"a": False}
    assert s._vote_plain is True


def test_a_truncated_chunk_is_split_and_retried(tmp_path):
    def rule(kw, streaming):
        prompt = kw["messages"][0]["content"]
        if prompt.count("id=") > 1:  # too many questions to answer in one reply
            return resp("", "max_tokens")
        return resp('{"answerable": ["a"]}' if "id=a" in prompt else '{"answerable": []}')

    s = summarizer(tmp_path, rule)
    chunk = [{"id": x, "question": "q", "answer": "0"} for x in ("a", "b")]
    assert s._judge_chunk("claude-sonnet-5", session(), SUMMARY_TEXT, chunk) == {"a": True, "b": False}
    assert s.calls == 3  # the whole chunk, then each half


def test_splitting_stops_at_the_depth_bound(tmp_path):
    s = summarizer(tmp_path, lambda kw, streaming: resp("", "max_tokens"))
    chunk = [{"id": str(i), "question": "q", "answer": "0"} for i in range(8)]
    assert s._judge_chunk("claude-sonnet-5", session(), SUMMARY_TEXT, chunk) == {}
    assert s.calls == 7  # 1 + 2 + 4, then the depth bound stops the recursion


def test_effort_is_sent_only_to_models_on_the_shared_allowlist(tmp_path):
    s = summarizer(tmp_path, lambda kw, streaming: resp('{"answerable": []}'))
    s._vote_call("claude-sonnet-5", session(), "q", structured=True)
    s._vote_call("claude-haiku-4-5", session(), "q", structured=True)
    s._vote_call("claude-sonnet-4-5", session(), "q", structured=True)
    s._vote_call("some-other-model", session(), "q", structured=False)
    cfgs = [kw.get("output_config") for _, kw in s.client.log]
    assert cfgs[0]["effort"] == "low" and "format" in cfgs[0]
    assert "effort" not in cfgs[1] and "effort" not in cfgs[2]  # both reject it
    assert cfgs[3] is None
    assert all(kw["max_tokens"] == 16000 for _, kw in s.client.log)


def test_unusable_votes_never_become_covered(tmp_path):
    s = summarizer(tmp_path, lambda kw, streaming: resp("no idea", "max_tokens"))
    facts = [{"id": "a", "kind": "exit_code", "question": "q", "answer": "0", "meta": {"path": "x.py"}}]
    rec = s._coverage(session(), SUMMARY_TEXT, facts)
    assert rec["coverage"] == {"a": "unknown"}
    assert rec["coverage_warning"] == "no_covered"
    assert rec["judge_mode"] == "two-judge" and rec["sampled_ids"] == ["a"]


def test_single_judge_mode_votes_once(tmp_path):
    s = summarizer(tmp_path, lambda kw, streaming: resp('{"answerable": ["a"]}'),
                   summary_model="m", verify_model="m")
    facts = [{"id": "a", "kind": "exit_code", "question": "q", "answer": "0", "meta": {"path": "x.py"}},
             {"id": "b", "kind": "exit_code", "question": "q", "answer": "1", "meta": {"path": "x.py"}}]
    rec = s._coverage(session(), SUMMARY_TEXT, facts)
    assert rec["judge_mode"] == "single-judge" and rec["vote_mode"] == "structured"
    assert rec["coverage"] == {"a": "covered", "b": "lost"}
    assert s.calls == 1


# --------------------------------------------------------------------------- pure helpers


def test_merge_votes_handles_unanimity_splits_and_missing_opinions():
    facts = [{"id": x} for x in "abcd"]
    votes = [{"a": True, "b": True, "c": False}, {"a": True, "b": False, "c": False}]
    assert _merge_votes(facts, votes) == {"a": "covered", "b": "disagree", "c": "lost", "d": "unknown"}
    assert _merge_votes(facts, []) == dict.fromkeys("abcd", "unknown")
    assert _merge_votes(facts, [{}, {}]) == dict.fromkeys("abcd", "unknown")


def test_parse_ids_tolerates_prose_and_rejects_junk():
    assert _parse_ids('Sure!\n{"answerable": ["a", "b"]}\nHope that helps.') == {"a", "b"}
    assert _parse_ids('{"other": 1} then {"answerable": []}') == set()
    assert _parse_ids("a: yes, b: no") is None
    assert _parse_ids("") is None
    assert _parse_ids(None) is None


def test_parse_prose_verdicts_reads_the_replies_deepseek_actually_sent():
    # verbatim from a real run: ids shortened to the event id, em dashes, bold, backticks
    text = (
        "- b00002: Yes — the summary states `python -m pytest -v` failed with exit code 2.\n"
        "- b00003: **No** — the summary says `python -m ruff check .` exited with code 0, not 1.\n"
        "- b00008: No — the summary mentions a file inventory but no exit code.\n"
        "c00001: no  \n"
    )
    ids = {"b00002:exit", "b00003:exit", "b00008:exit", "c00001:exit"}
    assert _parse_prose_verdicts(text, ids) == {
        "b00002:exit": True,
        "b00003:exit": False,
        "b00008:exit": False,
        "c00001:exit": False,
    }


@pytest.mark.parametrize(
    "text",
    [
        "- c1: Yes\n- c2: No",
        "1. c1: Yes\n2. c2: No",
        "1) c1: Yes\n2) c2: No",
        '"c1": Yes\n"c2": No',
        "**c1**: Yes — stated verbatim\n`c2`: No, not mentioned",
        "id=c1: yes\nid=c2: no",
    ],
)
def test_parse_prose_verdicts_accepts_common_list_formats(text):
    assert _parse_prose_verdicts(text, {"c1:exit", "c2:exit"}) == {"c1:exit": True, "c2:exit": False}


def test_parse_prose_verdicts_is_partial_and_refuses_junk():
    ids = {"a:exit", "b:exit"}
    # only `a` gets a verdict; `b` stays absent, so it becomes `unknown` rather than a "no"
    assert _parse_prose_verdicts("a: Yes, and b is unclear", ids) == {"a:exit": True}
    assert _parse_prose_verdicts("The summary does not contain any exit codes.", ids) is None
    assert _parse_prose_verdicts("a: maybe", ids) is None  # no explicit yes/no token
    assert _parse_prose_verdicts("", ids) is None
    assert _parse_prose_verdicts(None, ids) is None
    assert _parse_prose_verdicts("a: yes", set()) is None


def test_ambiguous_event_prefixes_are_not_guessed():
    ids = {"c1:def:alpha", "c1:def:beta", "c2:exit"}
    labels = _id_labels(ids)
    assert "c1" not in labels  # one line cannot decide two facts
    assert labels["c2"] == "c2:exit"
    assert _parse_prose_verdicts("- c1: Yes\n- c2: Yes", ids) == {"c2:exit": True}


def test_append_prompt_merges_into_a_trailing_user_message():
    msgs = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    _append_prompt(msgs)
    assert len(msgs) == 1 and [b["text"] for b in msgs[0]["content"]] == ["hi", SUMMARY_PROMPT]
    msgs = [{"role": "assistant", "content": [{"type": "text", "text": "done"}]}]
    _append_prompt(msgs)
    assert len(msgs) == 2 and msgs[-1]["role"] == "user"


def test_textify_flattens_tool_blocks():
    msgs = [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "a"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "1\t2"},
                                     {"type": "text", "text": "banner"}]},
    ]
    out = _textify(msgs)
    assert [b["type"] for m in out for b in m["content"]] == ["text", "text", "text"]
    assert out[0]["content"][0]["text"] == '[tool_use Read] {"file_path": "a"}'
    assert out[1]["content"][0]["text"] == "[tool_result] 1\t2"
    assert msgs[0]["content"][0]["type"] == "tool_use"  # input untouched


def test_chunks_are_bounded_and_lossless():
    assert _chunks(list(range(9)), 4) == [[0, 1, 2, 3], [4, 5, 6, 7], [8]]
    assert _chunks([], 4) == []


def test_cache_key_tracks_only_the_summary_inputs():
    base = cache_key(HISTORY, "m-sum")
    assert base == cache_key(HISTORY, "m-sum")
    assert base != cache_key(HISTORY, "m-sum-2")
    assert base != cache_key(HISTORY + [{"role": "assistant", "content": []}], "m-sum")


def test_judgement_key_tracks_the_vote_inputs(monkeypatch):
    facts = [{"id": "a", "question": "q?", "answer": "0"}]
    base = judgement_key(facts, "m-ver", "two-judge")
    assert base == judgement_key(facts, "m-ver", "two-judge")
    assert base != judgement_key(facts, "m-ver-2", "two-judge")
    assert base != judgement_key(facts, "m-ver", "single-judge")
    assert base != judgement_key([{"id": "a", "question": "different?", "answer": "0"}], "m-ver", "two-judge")
    assert base != judgement_key(facts + [{"id": "b", "question": "q2?", "answer": "1"}], "m-ver", "two-judge")
    monkeypatch.setattr(S, "VERIFY_JSON_HINT", "answer in JSON, please")
    assert base != judgement_key(facts, "m-ver", "two-judge")


def test_empty_strata_names_only_achievable_ones():
    facts = [{"id": "a", "kind": "exit_code", "meta": {"command": "ls"}}]
    missing = empty_strata(facts, set())
    assert "exit_code/dropped" not in missing
    assert "def_line/retained" in missing  # the D1 recoverable signal this session lacks
    # only def_line facts carry a path, so no other kind can ever be on the retained side
    assert not [name for name in missing if name.endswith("/retained") and not name.startswith("def_line")]
    assert empty_strata([], set()) == ["def_line/retained", "def_line/dropped",
                                       "test_status/dropped", "exit_code/dropped"]


# --------------------------------------------------------------------------- record caching


def fact_session() -> Session:
    """One Bash call before a compaction, so `pre_compact_facts` yields exactly `c1:exit`."""
    call = ToolCall(id="c1", tool="Bash", args={"command": "pytest -q"}, tool_use_id="t1",
                    full_text="ok", exit_code=1)
    return Session(session_id="sess-2", seed=3, repo="rich", events=[call, Compact(id="k1")])


def summary_or_vote(kw, streaming):
    return resp(SUMMARY_TEXT) if "system" in kw else resp('{"answerable": ["c1:exit"]}')


def test_vote_prompt_change_reuses_the_summary_and_redoes_only_the_coverage(tmp_path, monkeypatch):
    sess = fact_session()
    first = summarizer(tmp_path, summary_or_vote)
    assert first.summarize(sess, HISTORY) == SUMMARY_TEXT
    assert first.client.kinds() == ["stream", "create", "create"]  # one summary, two voters
    assert first.last_coverage["sess-2"] == {"c1:exit": "covered"}
    record = next(tmp_path.glob("cache/summaries/*.json"))
    before = json.loads(record.read_text())

    monkeypatch.setattr(S, "VERIFY_JSON_HINT", "answer in JSON, please")
    second = summarizer(tmp_path, summary_or_vote)
    assert second.summarize(sess, HISTORY) == SUMMARY_TEXT
    assert second.client.kinds() == ["create", "create"]  # summary cached, judgement redone
    after = json.loads(record.read_text())
    assert after["summary"] == before["summary"]
    assert after["judgement_key"] != before["judgement_key"]

    third = summarizer(tmp_path, summary_or_vote)
    third.summarize(sess, HISTORY)
    assert third.client.kinds() == []  # both halves now match: no API call at all


# --------------------------------------------------------------------------- fact sampling


def fake_facts() -> list[dict]:
    out = []
    for kind, n in (("exit_code", 200), ("test_status", 60), ("def_line", 12)):
        for i in range(n):
            path = "kept.py" if i % 3 == 0 else f"gone{i}.py"
            out.append({"id": f"{kind}-{i}", "kind": kind, "meta": {"path": path}})
    return out


def test_sample_facts_is_capped_stratified_and_deterministic():
    facts, retained = fake_facts(), {"kept.py"}
    first = sample_facts(facts, session(), retained, limit=100)
    assert len(first) == 100
    assert [f["id"] for f in first] == [f["id"] for f in sample_facts(facts, session(), retained, limit=100)]
    assert [f["id"] for f in first] != [f["id"] for f in sample_facts(facts, session(seed=8), retained, limit=100)]
    kinds = {f["kind"] for f in first}
    assert kinds == {"exit_code", "test_status", "def_line"}
    assert {f["meta"]["path"] in retained for f in first} == {True, False}
    # round-robin: the scarce stratum is not swamped by the abundant one
    assert sum(f["kind"] == "def_line" for f in first) >= 12


def test_sample_facts_returns_everything_when_under_the_limit():
    facts = fake_facts()[:5]
    assert len(sample_facts(facts, session(), set(), limit=100)) == 5
