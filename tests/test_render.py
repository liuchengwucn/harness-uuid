import json
import warnings

import pytest

from harness_uuid.config import Settings, get_settings
from harness_uuid.fill.bash import BashCorpus, _host_home
from harness_uuid.fill.tools import number_lines
from harness_uuid.render import templates as T
from harness_uuid.render.materialize import Renderer
from harness_uuid.render.validate import validate
from harness_uuid.skeleton.dist import Distributions
from harness_uuid.skeleton.events import Compact, Session, ToolCall, UserTurn
from harness_uuid.skeleton.sampler import CorpusIndex, Requirements, Sampler

HAS_CORPUS = (get_settings().corpus_dir / "index.json").exists()
needs_corpus = pytest.mark.skipif(not HAS_CORPUS, reason="corpus not built")
HOST_HOME = _host_home(get_settings().corpus_dir) or "/Users/__nobody__"
HOST_USER = HOST_HOME.rsplit("/", 1)[1]

FILE_A = "import os\n\ndef alpha():\n    return 1\n\nclass Beta:\n    pass\n"


def assert_no_host_tells(text: str) -> None:
    """The cached outputs leak the build machine's home *and* its bare username (`ls -la`)."""
    assert HOST_HOME not in text
    assert HOST_USER not in text
    assert "Installed " not in text  # uv preamble


# --------------------------------------------------------------------------- validator


def test_validate_catches_broken_pairing():
    ok = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "x"},
                {"type": "text", "text": "banner"},
            ],
        },
    ]
    assert validate(ok) == []
    bad = ok[:2] + [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "banner"},
                {"type": "tool_result", "tool_use_id": "t1", "content": "x"},
            ],
        }
    ]
    assert validate(bad)
    assert validate(ok[:2] + [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "zz", "content": "x"}]}])
    assert validate([])


def test_validate_rejects_empty_blocks():
    msgs = [{"role": "user", "content": [{"type": "text", "text": ""}]}]
    assert validate(msgs) == ["0.0: empty text block"]
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": ""}]},
    ]
    assert validate(msgs) == ["2.0: empty tool_result block"]


def test_validate_reports_malformed_messages_instead_of_raising():
    assert validate([{"role": "user"}]) == ["0: missing content key"]
    misplaced = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "x"}]},
    ]
    assert any("tool_result block in an assistant message" in e for e in validate(misplaced))
    bad_input = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": "nope"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "x"}]},
    ]
    assert any("tool_use input must be a dict" in e for e in validate(bad_input))
    assert validate([{"role": "user", "content": [{"text": "x"}]}]) == ["0.0: block missing type"]
    assert validate([{"role": "user", "content": "str"}]) == ["0: content must be a list of blocks, got str"]
    assert validate([{"role": "user", "content": ["str"]}]) == ["0.0: block must be a dict, got str"]
    assert validate(["nope"]) == ["first message must be user", "0: message must be a dict, got str"]


def test_preview_cuts_on_bytes_without_breaking_characters():
    # 5 bytes lands mid-character; the dangling byte is dropped rather than mojibaked
    assert T.preview("é" * 10, 5) == "> éé"
    assert T.kb(2048) == "2" and T.kb(1536) == "1.5"


# --------------------------------------------------------------------------- real corpus


class _NoSummary:
    def summarize(self, session, messages_before):
        return "1. Primary Request and Intent:\n(test summary)\n"


def _render(seed: int, req: Requirements, summarizer=_NoSummary()):
    st = get_settings()
    corpus = CorpusIndex.load(st.corpus_dir, st.read_token_cap * st.chars_per_token, st.bash_persist_chars)
    session = Sampler(Distributions.load(st.calib_path), corpus).sample(seed, req)
    bash = BashCorpus(st.corpus_dir / "cmd_outputs.jsonl", st.corpus_dir)
    return session, Renderer(st, bash, summarizer).render(session)


@needs_corpus
@pytest.mark.parametrize("seed", [11, 12, 13, 14, 15])
def test_render_real_corpus_is_api_valid(seed):
    req = Requirements(bg=2, orphan_external=1, orphan_compact=1, truncate=1, overflow=1, compact=True, min_calls=40)
    s, r = _render(seed, req)
    assert validate(r.messages) == []
    assert r.messages[0]["content"][0]["text"].startswith("This session is being continued")
    assert [e for e in s.events if e.kind == "call" and e.truncate]
    assert [e for e in s.events if e.kind == "call" and e.overflow]
    text = json.dumps(r.messages)
    assert_no_host_tells(text)
    # every required mechanism survives the compaction boundary and is visible to the model
    assert "[Truncated: PARTIAL view" in text and "<persisted-output>" in text
    notified = {e.shell_id for e in s.events if e.kind == "notify" and not e.orphan}
    assert any(f"<task-id>{sid}</task-id>" in text for sid in notified)
    compact = s.events[s.compact_index()]
    assert compact.retained_files and all(not rel.startswith("/") for rel in compact.retained_files)
    assert set(compact.retained_shown) == set(compact.retained_files)
    rereads = "\n".join(b["text"] for b in r.messages[0]["content"][1:])  # ...the re-reads are absolute
    for rel in compact.retained_files:
        assert f'"file_path": "/Users/dev/Projects/{s.repo}/{rel}"' in rereads
    # index contract: pre-compaction events are gone, every later event has an entry
    assert set(r.index) == {e.id for e in s.events[s.compact_index() :]}
    for _eid, (mi, bi) in r.index.items():
        assert 0 <= mi < len(r.messages) and 0 <= bi < len(r.messages[mi]["content"])
    assert r.chars_before[-1] > 0 and r.chars_before == sorted(r.chars_before)


@needs_corpus
def test_render_without_compaction_needs_no_summarizer():
    """Seed 30 draws no compaction, so every mechanism stays visible and no summarizer is needed."""
    from harness_uuid.skeleton.sampler import USER_TASKS

    req = Requirements(bg=2, orphan_external=1, truncate=1, overflow=1, min_calls=20)
    s, r = _render(30, req, summarizer=None)
    assert s.compact_index() is None
    assert validate(r.messages) == []
    assert r.messages[0]["content"][0]["text"] in USER_TASKS
    assert set(r.index) == {e.id for e in s.events}
    text = json.dumps(r.messages)
    assert "[Truncated: PARTIAL view" in text and "<persisted-output>" in text
    assert "<task-notification>" in text and "Command running in background with ID:" in text
    assert_no_host_tells(text)


# --------------------------------------------------------------------------- synthetic repo


def _tiny_corpus(tmp_path, records=()):
    corpus_dir = tmp_path / "corpus"
    pkg = corpus_dir / "repos" / "x" / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "a.py").write_text(FILE_A)
    (pkg / "b.py").write_text("from .a import alpha\n")
    (corpus_dir / "cmd_outputs.jsonl").write_text("".join(json.dumps(rec) + "\n" for rec in records))
    return corpus_dir


def _render_events(corpus_dir, events, summarizer=None, **settings):
    st = Settings(corpus_dir=corpus_dir, **settings)
    session = Session("sid", 0, "x", events)
    with warnings.catch_warnings():  # a tmp corpus has no /Users/<name> component to scrub
        warnings.simplefilter("ignore")
        bash = BashCorpus(corpus_dir / "cmd_outputs.jsonl", corpus_dir)
    return session, Renderer(st, bash, summarizer).render(session), st


def _tiny_session(tmp_path, read_token_cap=10):
    """A hand-built session over a two-file repo.

    Grep/Glob are ~0.2% of calibrated tool calls, so a sampled session almost never contains
    one; the path rendering is pinned here instead of hoping a seed happens to draw them.
    """
    events = [
        UserTurn(id="u0", text="hi"),
        ToolCall(id="c1", tool="Read", args={"file_path": "pkg/a.py"}, tool_use_id="t1"),
        ToolCall(id="c2", tool="Grep", args={"pattern": "alpha", "output_mode": "files_with_matches"}, tool_use_id="t2"),
        ToolCall(id="c3", tool="Glob", args={"pattern": "pkg/*.py"}, tool_use_id="t3"),
        ToolCall(id="c4", tool="Edit", args={"file_path": "pkg/a.py", "old_string": "a", "new_string": "b"}, tool_use_id="t4"),
    ]
    s, r, _ = _render_events(_tiny_corpus(tmp_path), events, read_token_cap=read_token_cap)
    return s, r


def test_read_result_is_never_empty(tmp_path):
    """A cap below the first line would render an empty tool_result, which the API rejects."""
    _, r = _tiny_session(tmp_path, read_token_cap=1)
    result = next(b["content"] for m in r.messages for b in m["content"]
                  if b["type"] == "tool_result" and b["tool_use_id"] == "t1")
    assert result == "(no output)"
    assert validate(r.messages) == []


def test_model_sees_absolute_paths_while_events_stay_relative(tmp_path):
    cwd = "/Users/dev/Projects/x"
    s, r = _tiny_session(tmp_path)
    assert validate(r.messages) == []
    # the event model keeps repo-relative paths: ask/grade key on them
    assert [e.args["file_path"] for e in s.events if e.kind == "call" and "file_path" in e.args] == ["pkg/a.py"] * 2
    inputs = {b["name"]: b["input"] for m in r.messages for b in m["content"] if b["type"] == "tool_use"}
    assert inputs["Read"]["file_path"] == f"{cwd}/pkg/a.py"
    assert inputs["Edit"]["file_path"] == f"{cwd}/pkg/a.py"
    assert inputs["Grep"] == {"pattern": "alpha", "output_mode": "files_with_matches", "path": cwd}
    assert inputs["Glob"] == {"pattern": "pkg/*.py", "path": cwd}
    results = {b["tool_use_id"]: b["content"] for m in r.messages for b in m["content"] if b["type"] == "tool_result"}
    assert results["t2"] == f"Found 2 files\n{cwd}/pkg/a.py\n{cwd}/pkg/b.py"
    assert results["t3"] == f"{cwd}/pkg/a.py\n{cwd}/pkg/b.py"
    assert results["t4"] == f"The file {cwd}/pkg/a.py has been updated successfully."
    banner = next(b["text"] for m in r.messages for b in m["content"] if b["type"] == "text" and b["text"].startswith("["))
    assert banner.startswith(f"[Truncated: PARTIAL view — {cwd}/pkg/a.py: showing lines 1-2 of 7 total")


def test_edit_args_are_rewritten_to_a_real_line_of_the_file(tmp_path):
    s, r = _tiny_session(tmp_path)
    edit = s.by_id("c4")
    old, new = edit.args["old_string"], edit.args["new_string"]
    assert old in FILE_A.splitlines() and len(old.strip()) >= 10
    assert FILE_A.count(old + "\n") == 1  # a unique anchor line
    assert new == old + "  # reviewed" and new != old
    inputs = {b["name"]: b["input"] for m in r.messages for b in m["content"] if b["type"] == "tool_use"}
    assert inputs["Edit"]["old_string"] == old  # the event model matches what the model saw


def test_apply_edit_anchors_on_whole_lines(tmp_path):
    """A shallow anchor is a substring of an earlier, deeper-indented line with the same text.

    `_edit_strings` only guarantees the anchor is unique among *lines*, so a substring
    replacement would silently rewrite the deeper line instead of the one that was chosen.
    """
    corpus_dir = _tiny_corpus(tmp_path)
    repo_dir = corpus_dir / "repos" / "x"
    text = "def outer():\n    if flag:\n        return compute(value)\n    return compute(value)\n"
    (repo_dir / "pkg" / "c.py").write_text(text)
    old = "    return compute(value)"
    overlay: dict[str, str] = {}
    Renderer(Settings(corpus_dir=corpus_dir), None)._apply_edit(overlay, repo_dir, "pkg/c.py", old, old + "  # reviewed")
    before, after = text.splitlines(), overlay["pkg/c.py"].splitlines()
    changed = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
    assert changed == [3], f"edited the wrong line: {changed}"
    assert after[2] == "        return compute(value)"  # the deeper line is untouched
    assert after[3] == "    return compute(value)  # reviewed"
    assert overlay["pkg/c.py"].endswith("\n")  # the trailing line ending survives


def test_edits_are_visible_to_later_reads_and_greps(tmp_path):
    """An Edit stages an overlay: the rest of the session sees the edited file, the clone does not."""
    corpus_dir = _tiny_corpus(tmp_path)
    events = [
        UserTurn(id="u0", text="hi"),
        ToolCall(id="c1", tool="Read", args={"file_path": "pkg/b.py"}, tool_use_id="t0"),
        ToolCall(id="c2", tool="Edit", args={"file_path": "pkg/b.py", "old_string": "__OLD__", "new_string": "__NEW__"}, tool_use_id="t1"),
        ToolCall(id="c3", tool="Read", args={"file_path": "pkg/b.py"}, tool_use_id="t2"),
        ToolCall(id="c4", tool="Grep", args={"pattern": "import alpha", "output_mode": "content"}, tool_use_id="t3"),
        ToolCall(id="c5", tool="Read", args={"file_path": "pkg/a.py"}, tool_use_id="t4"),
    ]
    s, r, _ = _render_events(corpus_dir, events, read_token_cap=10_000)
    assert validate(r.messages) == []
    # pkg/b.py holds exactly one usable line, so the chosen anchor is deterministic
    assert s.by_id("c2").args["old_string"] == "from .a import alpha"
    assert s.by_id("c2").args["new_string"] == "from .a import alpha  # reviewed"
    res = {b["tool_use_id"]: b["content"] for m in r.messages for b in m["content"] if b["type"] == "tool_result"}
    assert res["t0"] == number_lines(["from .a import alpha"])  # read before the edit
    assert res["t2"] == number_lines(["from .a import alpha  # reviewed"])  # and after it
    assert s.by_id("c3").full_text == "from .a import alpha  # reviewed\n"  # GT sees the edit too
    assert res["t3"].endswith("/pkg/b.py:1:from .a import alpha  # reviewed")  # so does Grep
    assert res["t4"] == number_lines(FILE_A.splitlines())  # a different file is unaffected
    assert (corpus_dir / "repos" / "x" / "pkg" / "b.py").read_text() == "from .a import alpha\n"
    # the overlay is per-render, not per-process: re-rendering yields the identical transcript
    assert _render_events(corpus_dir, events, read_token_cap=10_000)[1].messages == r.messages


def test_bash_empty_and_failing_results(tmp_path):
    records = [
        {"repo": "x", "command": "git status --short", "rep": 0, "output": "", "exit_code": 0},
        {"repo": "x", "command": "pytest -q", "rep": 0, "output": "1 failed\n", "exit_code": 1},
    ]
    events = [
        UserTurn(id="u0", text="hi"),
        ToolCall(id="c1", tool="Bash", args={"command": "git status --short"}, tool_use_id="t1"),
        ToolCall(id="c2", tool="Bash", args={"command": "pytest -q"}, tool_use_id="t2"),
    ]
    s, r, _ = _render_events(_tiny_corpus(tmp_path, records), events)
    assert validate(r.messages) == []
    blocks = {b["tool_use_id"]: b for m in r.messages for b in m["content"] if b["type"] == "tool_result"}
    assert blocks["t1"]["content"] == "(no output)" and "is_error" not in blocks["t1"]
    assert blocks["t2"]["content"] == "1 failed\n\nExit code 1" and blocks["t2"]["is_error"] is True
    assert s.by_id("c2").exit_code == 1


def test_persisted_overflow_still_shows_its_exit_code(tmp_path):
    records = [{"repo": "x", "command": "pytest -v", "rep": 0, "output": "line\n" * 500, "exit_code": 2}]
    events = [
        UserTurn(id="u0", text="hi"),
        ToolCall(id="c1", tool="Bash", args={"command": "pytest -v"}, tool_use_id="t1"),
    ]
    s, r, _ = _render_events(_tiny_corpus(tmp_path, records), events, bash_persist_chars=100, preview_bytes=1024)
    assert validate(r.messages) == []
    block = next(b for m in r.messages for b in m["content"] if b["type"] == "tool_result")
    assert block["content"].startswith("<persisted-output>")
    assert "Preview (first 1KB):" in block["content"]
    assert block["content"].endswith("</persisted-output>\nExit code 2")
    assert block["is_error"] is True
    assert s.by_id("c1").overflow["size_kb"] == pytest.approx(2.4, abs=0.1)


def test_compact_reread_is_capped_like_a_fresh_read(tmp_path):
    events = [
        UserTurn(id="u0", text="hi"),
        ToolCall(id="c1", tool="Read", args={"file_path": "pkg/a.py"}, tool_use_id="t1"),
        Compact(id="k1"),
        ToolCall(id="c2", tool="Read", args={"file_path": "pkg/b.py"}, tool_use_id="t2"),
        UserTurn(id="u1", text="carry on"),
    ]
    s, r, st = _render_events(_tiny_corpus(tmp_path), events, summarizer=_NoSummary(), read_token_cap=10)
    assert validate(r.messages) == []
    compact = s.by_id("k1")
    assert compact.retained_files == ["pkg/a.py"]
    shown = Renderer(st, None)._cap_lines(FILE_A.splitlines())
    assert compact.retained_shown == {"pkg/a.py": len(shown)}
    reread = r.messages[0]["content"][1]["text"]
    assert reread.startswith('Called the Read tool with the following input: {"file_path": "/Users/dev/Projects/x/pkg/a.py"}')
    assert number_lines(shown) in reread
    assert "[Truncated: PARTIAL view — /Users/dev/Projects/x/pkg/a.py" in reread


def test_index_omits_pre_compaction_events(tmp_path):
    events = [
        UserTurn(id="u0", text="hi"),
        ToolCall(id="c1", tool="Read", args={"file_path": "pkg/a.py"}, tool_use_id="t1"),
        Compact(id="k1"),
        ToolCall(id="c2", tool="Read", args={"file_path": "pkg/b.py"}, tool_use_id="t2"),
        UserTurn(id="u1", text="carry on"),
    ]
    s, r, _ = _render_events(_tiny_corpus(tmp_path), events, summarizer=_NoSummary())
    assert set(r.index) == {"k1", "c2", "u1"}
    mi, bi = r.index["c2"]
    block = r.messages[mi]["content"][bi]
    assert block["type"] == "tool_use" and block["id"] == "t2"  # calls point at the tool_use
    assert r.messages[mi]["role"] == "assistant"


def test_chars_before_is_the_running_total_of_rendered_text(tmp_path):
    _, r = _tiny_session(tmp_path)
    total = 0
    for i, m in enumerate(r.messages):
        assert r.chars_before[i] == total
        for b in m["content"]:
            total += len(json.dumps(b["input"])) if b["type"] == "tool_use" else len(b.get("text", b.get("content", "")))
