from harness_uuid.ask.facts import def_line_facts, exit_code_facts, pre_compact_facts
from harness_uuid.ask.facts import test_status_facts as status_facts  # aliased: pytest would collect it
from harness_uuid.render.templates import abs_path
from harness_uuid.skeleton.events import BgIssue, Compact, Session, ToolCall, UserTurn

REPO = "rich"
FILE_TEXT = "\n".join(
    [
        "import os",              # 1
        "",                       # 2
        "def alpha():",           # 3
        "    return 1",           # 4
        "",                       # 5
        "class Beta:",            # 6
        "    def helper(self):",  # 7 (indented: not a top-level def)
        "        return 2",       # 8
        "",                       # 9
        "def dup():",             # 10
        "    pass",               # 11
        "",                       # 12
        "def dup():",             # 13 -- same name twice: no unique answer
        "    pass",               # 14
    ]
)
PYTEST_OUT = "\n".join(
    [
        "tests/test_a.py::test_one PASSED",     # 1
        "tests/test_a.py::test_two FAILED",     # 2
        "some unrelated line",                  # 3
        "tests/test_b.py::test_three SKIPPED",  # 4
        "tests/test_a.py::test_one PASSED",     # 5 -- rerun, ignored
    ]
)


def read_call(eid: str = "c1") -> ToolCall:
    return ToolCall(id=eid, tool="Read", args={"file_path": "src/mod.py"}, tool_use_id="tu1", full_text=FILE_TEXT)


def bash_call(eid: str = "c2") -> ToolCall:
    return ToolCall(
        id=eid,
        tool="Bash",
        args={"command": "python -m pytest -v"},
        tool_use_id="tu2",
        full_text=PYTEST_OUT,
        exit_code=1,
        ordinal=3,
    )


# --------------------------------------------------------------------------- facts


def test_def_line_facts_are_unique_names_with_absolute_paths():
    facts = def_line_facts(read_call(), REPO)
    assert {f.meta["name"]: f.line_no for f in facts} == {"alpha": 3, "Beta": 6}
    assert [f.answer for f in facts] == ["3", "6"]
    assert all(f.kind == "def_line" and f.event_id == "c1" for f in facts)
    alpha = next(f for f in facts if f.meta["name"] == "alpha")
    assert abs_path(REPO, "src/mod.py") in alpha.question
    assert alpha.meta["path"] == "src/mod.py"  # meta keeps the relative form
    assert alpha.meta["line_text"] == "def alpha():"
    assert next(f for f in facts if f.meta["name"] == "Beta").meta["line_text"] == "class Beta:"


def test_test_status_facts_keep_first_occurrence():
    facts = status_facts(bash_call())
    assert [(f.meta["nodeid"], f.answer, f.line_no) for f in facts] == [
        ("tests/test_a.py::test_one", "PASSED", 1),
        ("tests/test_a.py::test_two", "FAILED", 2),
        ("tests/test_b.py::test_three", "SKIPPED", 4),
    ]
    assert "python -m pytest -v" in facts[0].question


def test_exit_code_facts_from_background_issue():
    bg = BgIssue(id="b1", shell_id="sh1", command="pytest -q", tool_use_id="tu3", output_text="", exit_code=2, ordinal=4)
    (fact,) = exit_code_facts(bg)
    assert fact.answer == "2" and fact.kind == "exit_code" and fact.line_no is None
    # identified by command, not by ordinal: an ordinal is unanswerable from a prose summary
    assert "pytest -q" in fact.question and "call number" not in fact.question
    assert fact.meta["command"] == "pytest -q"


def test_pre_compact_facts_only_cover_events_before_the_boundary():
    post = read_call("c9")
    events = [UserTurn(id="u0", text="hi"), read_call(), bash_call(), Compact(id="k0"), post]
    session = Session(session_id="s1", seed=1, repo=REPO, events=events)
    facts = pre_compact_facts(session)
    assert {f.event_id for f in facts} == {"c1", "c2"}
    assert sum(f.kind == "exit_code" for f in facts) == 1
    assert sum(f.kind == "test_status" for f in facts) == 3
    assert sum(f.kind == "def_line" for f in facts) == 2
    no_compact = Session(session_id="s2", seed=1, repo=REPO, events=[e for e in events if e.kind != "compact"])
    assert pre_compact_facts(no_compact) == []


def test_pre_compact_facts_dedupe_exit_codes_by_command():
    rerun = bash_call("c3")
    rerun.tool_use_id, rerun.exit_code = "tu4", 0  # same command, different outcome
    other = ToolCall(id="c4", tool="Bash", args={"command": "ruff check ."}, tool_use_id="tu5",
                     full_text="All checks passed!", exit_code=0)
    events = [bash_call(), rerun, other, Compact(id="k0"), UserTurn(id="u1", text="go on")]
    facts = pre_compact_facts(Session(session_id="s3", seed=1, repo=REPO, events=events))
    exits = [f for f in facts if f.kind == "exit_code"]
    assert [(f.event_id, f.answer) for f in exits] == [("c2", "1"), ("c4", "0")]  # first run wins
