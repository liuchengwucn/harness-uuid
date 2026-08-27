import json

import pytest

from harness_uuid.skeleton.dist import Distributions
from harness_uuid.skeleton.events import Session
from harness_uuid.skeleton.sampler import (
    CorpusIndex,
    Requirements,
    Sampler,
    UnsatisfiedRequirements,
)


def _files(prefix="m"):
    files = [{"path": f"{prefix}{i}.py", "lines": 50, "chars": 2000, "identifiers": ["foo", "bar"]} for i in range(5)]
    files.append({"path": f"{prefix}big.py", "lines": 4000, "chars": 150_000, "identifiers": ["huge"]})
    return files


def _corpus():
    return CorpusIndex(
        repos={"r": {"path": "/x", "files": _files()}},
        big_files={"r": ["mbig.py"]},
        small_files={"r": [f"m{i}.py" for i in range(5)]},
        big_commands={"r": ["python -m pytest -v"]},
        all_commands={"r": ["python -m pytest -v", "ls -la"]},
    )


def _two_repo_corpus():
    """Only `rich` has big files and big commands; `poor` has neither."""
    return CorpusIndex(
        repos={"rich": {"path": "/a", "files": _files()}, "poor": {"path": "/b", "files": _files("p")}},
        big_files={"rich": ["mbig.py"], "poor": []},
        small_files={"rich": [f"m{i}.py" for i in range(5)], "poor": [f"p{i}.py" for i in range(5)]},
        big_commands={"rich": ["python -m pytest -v"], "poor": []},
        all_commands={"rich": ["python -m pytest -v", "ls -la"], "poor": ["ls -la"]},
    )


def _sampler(corpus=None, dist=None):
    return Sampler(dist or Distributions({}), corpus or _corpus())


FULL_REQ = Requirements(bg=2, orphan_external=1, orphan_compact=1, truncate=1, overflow=1, compact=True, min_calls=30)


def test_reproducible():
    a = _sampler().sample(7, Requirements(bg=1)).to_dict()
    b = _sampler().sample(7, Requirements(bg=1)).to_dict()
    assert a == b


def test_round_trip():
    s = _sampler().sample(11, FULL_REQ)
    assert Session.from_dict(s.to_dict()).to_dict() == s.to_dict()


def test_to_dict_is_json_serializable():
    s = _sampler().sample(11, FULL_REQ)
    assert json.loads(json.dumps(s.to_dict()))["session_id"] == s.session_id


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("extra", [{}, {"min_calls": 0, "max_calls": 25}])
def test_requirements_and_invariants(seed, extra):
    req = Requirements(**{**FULL_REQ.__dict__, **extra})
    s = _sampler().sample(seed, req)
    ev = s.events
    ci = s.compact_index()
    assert ci is not None
    if req.max_calls:
        # forced mechanisms are appended on top of the capped natural chain
        forced = req.truncate + req.overflow + req.bg
        assert sum(1 for e in ev if e.kind in ("call", "bg")) <= req.max_calls + forced
    notifies = [e for e in ev if e.kind == "notify"]
    assert sum(1 for n in notifies if n.orphan_cause == "external") == 1
    assert sum(1 for n in notifies if n.orphan_cause == "compact") == 1
    visible_ids = {e.tool_use_id for e in ev if e.kind in ("call", "bg")}
    for n in notifies:
        if n.orphan_cause == "external":
            assert n.tool_use_id not in visible_ids
            # dropped by the boundary is not the same as orphaned: an external orphan the model
            # never sees measures nothing, so it has to land on the visible side
            assert s.index_of(n.id) > ci
        else:
            issue = s.by_id(n.issue_id)
            assert s.index_of(issue.id) < s.index_of(n.id)
            if n.orphan_cause == "compact":
                assert s.index_of(issue.id) < ci < s.index_of(n.id)
            else:
                assert not (s.index_of(issue.id) < ci < s.index_of(n.id))
    # a required mechanism only counts if the model can still see it, i.e. after the boundary
    visible = ev[ci + 1 :]
    big_reads = [e for e in visible if e.kind == "call" and e.tool == "Read" and e.args["file_path"] == "mbig.py"]
    big_bash = [e for e in visible if e.kind == "call" and e.tool == "Bash" and e.args["command"] == "python -m pytest -v"]
    assert len(big_reads) >= req.truncate and len(big_bash) >= req.overflow
    pairs = [
        n
        for n in notifies
        if not n.orphan and s.index_of(n.id) > ci and s.index_of(s.by_id(n.issue_id).id) > ci
    ]
    assert len(pairs) >= req.bg
    bash_ordinals = [e.ordinal for e in ev if (e.kind == "call" and e.tool == "Bash") or e.kind == "bg"]
    assert bash_ordinals == list(range(1, len(bash_ordinals) + 1))


def test_allow_compact_false_never_draws_a_boundary():
    # `gen --no-llm` has no summariser, so a randomly drawn compaction would be unrenderable
    req = Requirements(bg=1, truncate=1, overflow=1, min_calls=10, allow_compact=False)
    sampler = _sampler(dist=Distributions({"compact_session_ratio": 1.0}))
    assert all(sampler.sample(seed, req).compact_index() is None for seed in range(200))
    # the flag only removes the *random* draw; an explicitly required boundary still happens
    assert sampler.sample(0, Requirements(**{**req.__dict__, "compact": True})).compact_index() is not None


def test_eligible_repos_filters_and_repo_choice_is_deterministic():
    s = _sampler(_two_repo_corpus())
    assert s.eligible_repos(Requirements()) == ["poor", "rich"]
    assert s.eligible_repos(Requirements(truncate=1)) == ["rich"]
    assert s.eligible_repos(Requirements(overflow=1)) == ["rich"]
    for seed in range(10):
        assert s.sample(seed, FULL_REQ).repo == "rich"
        assert s.sample(seed, Requirements()).repo == s.sample(seed, Requirements()).repo


def test_unsatisfied_requirements_when_no_repo_qualifies():
    c = _two_repo_corpus()
    c.repos.pop("rich")
    c.big_commands.pop("rich")
    c.big_files.pop("rich")
    c.small_files.pop("rich")
    c.all_commands.pop("rich")
    assert _sampler(c).eligible_repos(Requirements(overflow=1)) == ["poor"]
    with pytest.raises(UnsatisfiedRequirements, match="overflow"):
        _sampler(c).sample(0, Requirements(overflow=1, min_calls=20))


def test_injects_are_emitted_and_round_trip():
    dist = Distributions({"inject_per_1000_msgs": {"task_reminder": 50.0, "date_change": 50.0}})
    s = _sampler(dist=dist).sample(5, FULL_REQ)
    kinds = {e.kind for e in s.events}
    assert kinds == {"user", "call", "bg", "notify", "compact", "inject"}, kinds
    injects = [e for e in s.events if e.kind == "inject"]
    assert len(injects) >= 2
    dates = [e.text.split("current date is ")[1][:10] for e in injects if "current date is" in e.text]
    assert dates == sorted(dates)
    reminders = {e.text for e in injects if "tasks pending" in e.text}
    assert reminders  # randomized numbers -> content varies, but at least one exists
    assert Session.from_dict(s.to_dict()).to_dict() == s.to_dict()


def test_inject_dates_stay_monotone_across_the_year_boundary():
    import random

    s = _sampler()
    saw_next_year = False
    for seed in range(10):
        texts = s._inject_texts("date_change", 160, random.Random(seed))
        dates = [t.split("current date is ")[1][:10] for t in texts]
        assert len(dates) == 160
        assert dates == sorted(dates), f"seed={seed} rewound: {dates[:5]}"  # ISO dates sort lexicographically
        saw_next_year |= any(d.startswith("2027") for d in dates)
    assert saw_next_year, "expected at least one run to cross the December boundary"


def test_bg_requirement_is_forced_even_when_the_call_budget_has_no_room():
    """max_calls caps the natural chain only; a required mechanism is appended regardless."""
    s = _sampler().sample(0, Requirements(bg=2, min_calls=0, max_calls=1))
    assert sum(1 for e in s.events if e.kind == "notify" and not e.orphan) >= 2


@pytest.mark.parametrize(
    "transitions",
    [
        {},  # absent row
        {"Read": {"Other": 1.0}},  # row exists but every entry is excluded
        {"Read": {"Bash": 0.0, "Edit": 0.0}},  # row exists but carries no mass
    ],
)
def test_next_tool_falls_back_to_tool_share(transitions):
    import random

    d = Distributions({"tool_transitions": transitions, "tool_share": {"Bash": 1.0}})
    assert d.next_tool("Read", random.Random(0)) == "Bash"
