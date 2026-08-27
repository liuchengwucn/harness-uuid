import json

from harness_uuid.calib.reconstruct import reconstruct
from harness_uuid.calib.stats import compute


def _tool_use(tid, name, inp):
    return {"type": "tool_use", "id": tid, "name": name, "input": inp}


def _result(tid, text):
    return {"type": "tool_result", "tool_use_id": tid, "content": text}


def test_compute_counts_calls_twins_and_notify_distance():
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "go"}]},
        {"role": "assistant", "content": [_tool_use("t1", "Read", {"file_path": "a.py"})]},
        {"role": "user", "content": [_result("t1", "     1\tx")]},
        {"role": "assistant", "content": [_tool_use("t2", "Bash", {"command": "pytest"})]},
        {"role": "user", "content": [_result("t2", "Command running in background with ID: bab12cd34. Output is being written to: /tmp/x.output")]},
        {"role": "assistant", "content": [_tool_use("t3", "Read", {"file_path": "a.py"})]},
        {"role": "user", "content": [_result("t3", "     1\tx")]},
        {"role": "user", "content": [{"type": "text", "text": "<task-notification>\n<task-id>bab12cd34</task-id>\n<tool-use-id>t2</tool-use-id>\n<status>completed</status>\n</task-notification>"}]},
        {"role": "user", "content": [{"type": "text", "text": "<task-notification>\n<task-id>bzz</task-id>\n<tool-use-id>t9</tool-use-id>\n<status>completed</status>\n</task-notification>"}]},
    ]
    s = compute(msgs)
    assert s.n_calls == 3
    assert s.tool_counts["Read"] == 2 and s.tool_counts["Bash"] == 1
    assert s.transitions[("Read", "Bash")] == 1 and s.transitions[("Bash", "Read")] == 1
    assert s.twin_calls == 2 and s.max_twin == 2
    assert s.n_bg_issue == 1
    assert s.n_notify == 2 and s.notify_distance_msgs == [4]
    assert s.notify_orphans == [(8, "t9", None)]


def test_notification_without_tool_use_id_does_not_swallow_the_next_block():
    text = (
        "<task-notification>\n<event>progress</event>\n<task-id>bzz</task-id>\n"
        "<summary>still running</summary>\n</task-notification>\n"
        "<task-notification>\n<task-id>bab12cd34</task-id>\n<tool-use-id>t2</tool-use-id>\n"
        "<status>completed</status>\n</task-notification>"
    )
    msgs = [
        {"role": "assistant", "content": [_tool_use("t2", "Bash", {"command": "pytest"})]},
        {"role": "user", "content": [_result("t2", "Command running in background with ID: bab12cd34.")]},
        {"role": "user", "content": [{"type": "text", "text": text}]},
    ]
    s = compute(msgs)
    # exactly one id-bearing match, and it is the *second* block's id (not the first block's span)
    assert s.n_notify == 1
    assert s.notify_orphans == [] and s.notify_distance_msgs == [2]
    # the id-less block is counted separately so the undercount stays visible
    assert s.n_notify_no_id == 1


def _assistant_rec(msg_id, request_id, block, session_id="sess-old"):
    return {
        "type": "assistant",
        "sessionId": session_id,
        "requestId": request_id,
        "message": {"id": msg_id, "content": [block]},
    }


def _user_rec(block, session_id="sess-old"):
    return {"type": "user", "sessionId": session_id, "message": {"content": [block]}}


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


BANNER = "[Truncated: PARTIAL view of a.py, lines 1-100 of 900]"


def test_reconstruct_splits_non_consecutive_assistants_and_attaches_banner(tmp_path):
    path = _write_jsonl(
        tmp_path / "sess-new.jsonl",
        [
            _assistant_rec("m1", "r1", _tool_use("t1", "Read", {"file_path": "a.py"})),
            _user_rec(_result("t1", "     1\tx")),
            _assistant_rec("m1", "r1", _tool_use("t2", "Read", {"file_path": "b.py"})),
            {"type": "attachment", "attachment": {"type": "read_truncation_notice", "banner": BANNER}},
            _user_rec(_result("t2", "     1\ty")),
            {"type": "system", "subtype": "compact_boundary"},
        ],
    )
    view = reconstruct(path)

    # the file's own session id is its name; record 0 carries the resumed-from session id
    assert view.session_id == "sess-new"
    assert view.first_record_session_id == "sess-old"

    roles = [m["role"] for m in view.messages]
    assert roles == ["assistant", "user", "assistant", "user"]
    # a user record sits between the two assistant records, so they do NOT merge
    assert all(len([b for b in m["content"] if b["type"] == "tool_use"]) == 1
               for m in view.messages if m["role"] == "assistant")

    # the banner lands as a trailing text block on the user message following the attachment
    assert view.messages[3]["content"][-1] == {"type": "text", "text": BANNER}
    assert view.messages[1]["content"] == [_result("t1", "     1\tx")]

    assert view.attachment_types == {"read_truncation_notice": 1}
    assert view.compact_at == [4] and len(view.messages) == 4


def test_reconstruct_merges_consecutive_assistant_records_sharing_message_id(tmp_path):
    path = _write_jsonl(
        tmp_path / "sess-par.jsonl",
        [
            _assistant_rec("m1", "r1", _tool_use("t1", "Read", {"file_path": "a.py"})),
            _assistant_rec("m1", "r1", _tool_use("t2", "Read", {"file_path": "b.py"})),
            _user_rec(_result("t1", "     1\tx")),
            _user_rec(_result("t2", "     1\ty")),
        ],
    )
    view = reconstruct(path)

    assert [m["role"] for m in view.messages] == ["assistant", "user"]
    uses = [b for b in view.messages[0]["content"] if b["type"] == "tool_use"]
    assert [b["id"] for b in uses] == ["t1", "t2"]
    # consecutive user records merge into one message too
    assert len(view.messages[1]["content"]) == 2
    assert view.compact_at == []


def test_reconstruct_records_every_compaction_boundary_in_order(tmp_path):
    path = _write_jsonl(
        tmp_path / "sess-two.jsonl",
        [
            _assistant_rec("m1", "r1", _tool_use("t1", "Read", {"file_path": "a.py"})),
            {"type": "system", "subtype": "compact_boundary"},
            _user_rec({"type": "text", "text": "summary one"}),
            _assistant_rec("m2", "r2", _tool_use("t2", "Read", {"file_path": "b.py"})),
            {"type": "system", "subtype": "compact_boundary"},
            _user_rec({"type": "text", "text": "summary two"}),
        ],
    )
    view = reconstruct(path)

    assert len(view.messages) == 4
    assert view.compact_at == [1, 3]


def test_compute_measures_list_shaped_tool_result_content():
    joined = "aaa\nbb"
    msgs = [
        {"role": "assistant", "content": [_tool_use("t1", "Read", {"file_path": "a.py"})]},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1",
                         "content": [{"type": "text", "text": "aaa"}, {"type": "text", "text": "bb"}]}],
        },
    ]
    s = compute(msgs)
    assert s.result_chars["Read"] == [len(joined)]


def test_compute_marks_notification_across_compaction_boundary_as_compact_orphan():
    notification = ("<task-notification>\n<task-id>bzz</task-id>\n<tool-use-id>t1</tool-use-id>\n"
                    "<status>completed</status>\n</task-notification>")
    msgs = [
        {"role": "assistant", "content": [_tool_use("t1", "Bash", {"command": "pytest"})]},
        {"role": "user", "content": [{"type": "text", "text": "compaction summary"}]},
        {"role": "user", "content": [{"type": "text", "text": notification}]},
    ]
    # boundary at index 1 sits between the issuing tool_use (0) and the notification (2)
    s = compute(msgs, compact_at=[1])
    assert s.n_notify == 1
    assert s.notify_orphans == [(2, "t1", "compact")]
    assert s.notify_distance_msgs == [] and s.notify_distance_chars == []

    # without the boundary the same notification resolves normally
    s2 = compute(msgs)
    assert s2.notify_orphans == [] and s2.notify_distance_msgs == [2]
