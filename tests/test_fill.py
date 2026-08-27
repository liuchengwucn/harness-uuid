import json
import logging
import random
import warnings
from pathlib import Path

import pytest

from harness_uuid.fill.bash import BashCorpus
from harness_uuid.fill.tools import glob, grep, number_lines, read_file


def _repo(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("import os\n\ndef alpha():\n    return 1\n\nclass Beta:\n    pass\n")
    (tmp_path / "pkg" / "b.py").write_text("from .a import alpha\n")
    return tmp_path


def test_number_lines_format_matches_claude_code():
    assert number_lines(["x", "y"]) == "     1\tx\n     2\ty"


ROOT = "/Users/dev/Projects/x"


def test_read_grep_glob(tmp_path):
    repo = _repo(tmp_path)
    lines, text = read_file(repo, "pkg/a.py")
    assert lines[2] == "def alpha():" and text.endswith("pass\n")
    assert grep(repo, "alpha", display_root=ROOT) == f"Found 2 files\n{ROOT}/pkg/a.py\n{ROOT}/pkg/b.py"
    assert grep(repo, "alpha", "content", display_root=ROOT) == (
        f"{ROOT}/pkg/a.py:3:def alpha():\n{ROOT}/pkg/b.py:1:from .a import alpha"
    )
    assert grep(repo, "nowhere", display_root=ROOT) == "No files found"
    assert grep(repo, "nowhere", "content", display_root=ROOT) == "No matches found"
    # the pattern still matches the repo-relative path; only the printed path is absolute
    assert glob(repo, "pkg/*.py", display_root=ROOT) == f"{ROOT}/pkg/a.py\n{ROOT}/pkg/b.py"
    assert glob(repo, "*.md", display_root=ROOT) == "No files found"
    assert glob(repo, "pkg/*.py") == "pkg/a.py\npkg/b.py"  # no display_root -> relative


def test_grep_marks_truncated_results(tmp_path):
    repo = tmp_path
    for i in range(5):
        (repo / f"m{i}.py").write_text("alpha\n")
    out = grep(repo, "alpha", max_files=3)
    assert out.startswith("Found 3 files")
    assert out.endswith("(Results are truncated. Consider using a more specific path or pattern.)")


def test_grep_falls_back_to_a_literal_when_the_pattern_is_not_a_regex(tmp_path):
    (tmp_path / "a.py").write_text("cost is 3*(x\n")
    assert grep(tmp_path, "3*(x") == "Found 1 file\na.py"  # unbalanced paren -> re.error


def test_glob_double_star_spans_zero_or_more_directories(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "x.py").write_text("")
    (tmp_path / "tests" / "sub").mkdir()
    (tmp_path / "tests" / "sub" / "y.py").write_text("")
    (tmp_path / "setup.py").write_text("")
    assert glob(tmp_path, "tests/**/*.py") == "tests/sub/y.py\ntests/x.py"
    assert glob(tmp_path, "**/*.py") == "setup.py\ntests/sub/y.py\ntests/x.py"
    assert glob(tmp_path, "*.py") == "setup.py"  # a single star must not cross a separator


def test_skips_build_artifacts(tmp_path):
    repo = _repo(tmp_path)
    (repo / "build").mkdir()
    (repo / "build" / "c.py").write_text("def alpha():\n    pass\n")
    (repo / ".tox").mkdir()
    (repo / ".tox" / "d.py").write_text("def alpha():\n    pass\n")
    assert "build/c.py" not in grep(repo, "alpha")
    assert "build/c.py" not in glob(repo, "*/*.py")


def _bash_corpus(tmp_path: Path, output: str, corpus_dir: Path | None = None, repo: str = "x"):
    """`corpus_dir` may be a path that does not exist: only its shape is read, for the scrubs."""
    real = tmp_path / "corpus"
    (real / "repos" / repo).mkdir(parents=True)
    path = real / "cmd_outputs.jsonl"
    cmd = "python -m pytest -v"
    rec = {"repo": repo, "command": cmd, "rep": 0, "output": output, "exit_code": 1, "seconds": 1.0}
    path.write_text(json.dumps(rec) + "\n")
    with warnings.catch_warnings():  # a tmp corpus has no /Users/<name> component to scrub
        warnings.simplefilter("ignore")
        return BashCorpus(path, corpus_dir or real), cmd


def test_bash_corpus_scrubs_preamble_and_host_paths(tmp_path):
    abs_repo = str((tmp_path / "corpus" / "repos" / "x").resolve())
    output = (
        "   Building x @ file:///abs/x\n"
        "Installed 3 packages in 1ms\n"
        f"{abs_repo}/tests/test_a.py::test_one PASSED\n"
    )
    bc, cmd = _bash_corpus(tmp_path, output)
    text, code = bc.sample("x", cmd, random.Random(0))
    assert text.startswith("/Users/dev/Projects/x/tests/test_a.py::test_one PASSED")
    assert "Building" not in text and "Installed" not in text
    assert abs_repo not in text
    assert code == 1


def test_bash_corpus_scrubs_bare_username(tmp_path):
    # `ls -la` prints the owner in a column, with no path around it to anchor on
    output = "total 8\ndrwxrwxrwx@ 20 alicehacker  staff  640 Aug 26 18:06 .\n-rw-r--r--@  1 alicehacker  staff  95 setup.py\n"
    bc, cmd = _bash_corpus(tmp_path, output, corpus_dir=Path("/Users/alicehacker/Projects/harness-uuid/corpus"))
    text, _ = bc.sample("x", cmd, random.Random(0))
    assert "alicehacker" not in text
    assert text.splitlines()[1] == "drwxrwxrwx@ 20 dev  staff  640 Aug 26 18:06 ."


@pytest.mark.parametrize("user", ["dev", "root", "ab", "x"])
def test_bash_corpus_refuses_to_substitute_a_generic_username(tmp_path, user):
    """A blind token swap on a name like `root` or `build` would corrupt real output."""
    real = tmp_path / "corpus"
    (real / "repos" / "x").mkdir(parents=True)
    path = real / "cmd_outputs.jsonl"
    path.write_text(json.dumps({"repo": "x", "command": "ls -la", "output": f"drwx 1 {user} staff\n", "exit_code": 0}) + "\n")
    with pytest.warns(UserWarning, match="too generic"):
        bc = BashCorpus(path, Path(f"/Users/{user}/corpus"))
    assert bc.host_user is None
    text, _ = bc.sample("x", "ls -la", random.Random(0))
    assert f" {user} " in text  # left untouched rather than mangled


def test_bash_corpus_warns_when_the_host_home_is_unknown(tmp_path):
    real = tmp_path / "corpus"
    (real / "repos" / "x").mkdir(parents=True)
    path = real / "cmd_outputs.jsonl"
    path.write_text(json.dumps({"repo": "x", "command": "ls -la", "output": "ok\n", "exit_code": 0}) + "\n")
    with pytest.warns(UserWarning, match="cannot derive"):
        bc = BashCorpus(path, real)  # pytest's tmp dir has no /Users/<name> component
    assert bc.host_home is None and bc.host_user is None


@pytest.mark.parametrize("codes,expect_warning", [((1, 0), True), ((1, 1), False)])
def test_bash_corpus_flags_a_command_with_disagreeing_exit_codes(tmp_path, caplog, codes, expect_warning):
    """`ask` reads "the same command ran again" as "its exit code is back on screen"."""
    real = tmp_path / "corpus"
    (real / "repos" / "x").mkdir(parents=True)
    path = real / "cmd_outputs.jsonl"
    path.write_text(
        "".join(
            json.dumps({"repo": "x", "command": "pytest -q", "rep": i, "output": "out\n", "exit_code": c}) + "\n"
            for i, c in enumerate(codes)
        )
    )
    with caplog.at_level(logging.WARNING, logger="harness_uuid.fill.bash"), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the tmp corpus path has no /Users/<name> to scrub
        BashCorpus(path, real)
    hits = [r.getMessage() for r in caplog.records if "exit codes" in r.getMessage()]
    assert bool(hits) is expect_warning
    if expect_warning:
        assert "'pytest -q'" in hits[0] and "[0, 1]" in hits[0]


def test_bash_corpus_scrubs_trailing_preamble(tmp_path):
    # `corpus build` merges stdout+stderr, so uv's chatter can land at the end instead
    output = "tests/test_a.py::test_one PASSED\n   Building x @ file:///abs/x\nInstalled 3 packages in 1ms\n"
    bc, cmd = _bash_corpus(tmp_path, output)
    text, _ = bc.sample("x", cmd, random.Random(0))
    assert text == "tests/test_a.py::test_one PASSED\n"


def test_bash_corpus_unknown_command(tmp_path):
    bc, _ = _bash_corpus(tmp_path, "ok\n")
    assert bc.sample("x", "nosuchtool --help", random.Random(0)) == ("bash: nosuchtool: command not found", 127)
