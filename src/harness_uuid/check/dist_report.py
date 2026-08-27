"""Reference reports over the generated data: synthetic-vs-real shape, and item yield.

Neither is a gate. `calib/distributions.json` measures the *full* local transcript, boundaries
included, while the synthetic side can only measure what a rendered session still contains: a
compacted session starts at its summary, so the messages before the boundary are gone and every
statistic that spans one (notification distances, twin signatures, tool shares) is measured over
the visible window only. Rows are therefore expected to disagree, and the point of the table is
the *order of magnitude*, not equality.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from ..calib.build import _emp
from ..calib.stats import TOOLS, compute, transition_matrix

MISSING = "n/a"
UNSIZED = "no size"  # items written before `total_chars` existed, or with a non-numeric one
# `total_chars` buckets: roughly "fits anywhere", "a normal long session", "a big one",
# "only a long-context model". Upper bound of each bucket, in characters.
BUCKETS: tuple[tuple[int | None, str], ...] = (
    (32_000, "<32k"), (128_000, "32k-128k"), (512_000, "128k-512k"), (None, ">=512k"),
)
NOTE = (
    "\nnote: the real column is the full local transcript (compaction boundaries included); the\n"
    "synthetic column is what a rendered session still shows (a compacted one starts at its\n"
    "summary). Rows that span a boundary -- notify distances, twin rate, tool shares -- are\n"
    "therefore measured over different windows. Two more asymmetries: compact_rel_position is\n"
    "a fraction of the *event* index synthetically and of the *message* index in calib, and\n"
    "calls_per_session / max_twin_per_session exclude zero-call sessions in calib but not here.\n"
    "Reference only, not a gate."
)

SUM_KEYS = ("n_calls", "n_assistant_with_tools", "n_parallel", "twin_calls", "n_bg_issue",
            "n_notify", "n_notify_no_id", "n_reads", "n_bash", "n_trunc", "n_persist")


def synthetic_distributions(sessions_dir: Path) -> dict[str, Any]:
    """The same statistics `calib` computes, measured over `data/sessions/*.json` instead.

    `compute` is called with `compact_at=()` on purpose: the rendered messages of a compacted
    session begin at the summary, so there is no boundary left inside them to declare.
    """
    rng = random.Random(0)
    calls: list[int] = []
    nd_msgs: list[int] = []
    nd_chars: list[int] = []
    max_twin: list[int] = []
    compact_pos: list[float] = []
    tool_counts: Counter = Counter()
    transitions: Counter = Counter()
    tot: Counter = Counter()
    result_chars: dict[str, list[int]] = {}
    n = n_compact = n_files_skipped = 0
    for p in sorted(sessions_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text())
            messages, events = d["messages"], d["events"]
        except (OSError, ValueError, KeyError, TypeError):
            n_files_skipped += 1  # a half-written session must not take the whole report down
            continue
        s = compute(messages)
        n += 1
        calls.append(s.n_calls)
        nd_msgs += s.notify_distance_msgs
        nd_chars += s.notify_distance_chars
        max_twin.append(s.max_twin)
        tool_counts.update(s.tool_counts)
        transitions.update(s.transitions)
        for k, v in s.result_chars.items():
            result_chars.setdefault(k, []).extend(v)
        for key in SUM_KEYS:
            tot[key] += getattr(s, key)
        if any(e["kind"] == "compact" for e in events):
            n_compact += 1
            ci = next(i for i, e in enumerate(events) if e["kind"] == "compact")
            compact_pos.append(ci / max(1, len(events)))
    return {
        "n_sessions": n,
        "n_files_skipped": n_files_skipped,
        "calls_per_session": _emp(calls, rng),
        "tool_share": {t: tool_counts[t] / max(1, tot["n_calls"]) for t in (*TOOLS, "Other")},
        "tool_transitions": transition_matrix(transitions),
        "parallel_ratio": tot["n_parallel"] / max(1, tot["n_assistant_with_tools"]),
        "twin_rate": tot["twin_calls"] / max(1, tot["n_calls"]),
        "max_twin_per_session": _emp(max_twin, rng),
        "result_chars": {k: _emp(v, rng) for k, v in result_chars.items()},
        "bg_per_1000_calls": 1000.0 * tot["n_bg_issue"] / max(1, tot["n_calls"]),
        "notify_distance_msgs": _emp(nd_msgs, rng),
        "notify_distance_chars": _emp(nd_chars, rng),
        "orphan_rate": (tot["n_notify"] - len(nd_msgs)) / max(1, tot["n_notify"]),
        "notify_no_id_share": tot["n_notify_no_id"] / max(1, tot["n_notify"] + tot["n_notify_no_id"]),
        "truncate_per_1000_reads": 1000.0 * tot["n_trunc"] / max(1, tot["n_reads"]),
        "overflow_per_1000_bash": 1000.0 * tot["n_persist"] / max(1, tot["n_bash"]),
        "compact_session_ratio": n_compact / max(1, n),
        "compact_rel_position": _emp(compact_pos, rng),
    }


def _q(emp: Any, q: float) -> float | None:
    """The q-quantile of an `_emp` block (its `values` are already sorted), None if there is none.

    Deliberately the same index rule as `skeleton.dist.Empirical.quantile`, which is what the
    sampler draws with: a p90 in this table must mean what a p90 means to the generator. The only
    difference is the empty case -- `None` here so the column can read `n/a`, `nan` there.
    """
    v = (emp or {}).get("values") or [] if isinstance(emp, dict) else []
    return v[min(len(v) - 1, int(q * len(v)))] if v else None


def _fmt(x: Any, spec: str = ".3g") -> str:
    return MISSING if x is None else format(x, spec)


def _fmt_int(x: Any) -> str:
    """A count is a count: `895`, never `8.95e+02`."""
    return MISSING if x is None else f"{int(x)}"


def side_by_side(real: dict[str, Any], syn: dict[str, Any]) -> str:
    """One table: every shape statistic, measured over the local corpus and over the synthetic one.

    A missing key (no `calib/distributions.json`, an angle a corpus never produced) renders as
    `n/a` rather than raising, so the report works before `calib` has ever been run.
    """
    rows = [("metric", "real", "synthetic")]
    for key in ("n_sessions", "n_files_skipped"):
        # skipped files are the caveat on every other row: a report over half the corpus is
        # not a report over the corpus, and silence would hide that
        rows.append((key, _fmt_int(real.get(key)), _fmt_int(syn.get(key))))
    for key in ("calls_per_session", "notify_distance_msgs", "notify_distance_chars",
                "max_twin_per_session", "compact_rel_position"):
        for q in (0.5, 0.9):
            rows.append((f"{key} p{int(q * 100)}", _fmt(_q(real.get(key), q)), _fmt(_q(syn.get(key), q))))
    for key in ("parallel_ratio", "twin_rate", "bg_per_1000_calls", "orphan_rate", "notify_no_id_share",
                "truncate_per_1000_reads", "overflow_per_1000_bash", "compact_session_ratio"):
        rows.append((key, _fmt(real.get(key)), _fmt(syn.get(key))))
    for t in TOOLS:
        rows.append((f"tool_share {t}",
                     _fmt(real.get("tool_share", {}).get(t), ".3f"),
                     _fmt(syn.get("tool_share", {}).get(t), ".3f")))
        rows.append((f"result_chars {t} p50",
                     _fmt(_q(real.get("result_chars", {}).get(t), 0.5)),
                     _fmt(_q(syn.get("result_chars", {}).get(t), 0.5))))
    return _table(rows) + "\n" + NOTE


def size_bucket(chars: Any) -> str:
    """Which context-size bucket an item's `total_chars` falls in, `UNSIZED` if it has none."""
    if not isinstance(chars, (int, float)) or isinstance(chars, bool):
        return UNSIZED
    for upper, label in BUCKETS:
        if upper is None or chars < upper:
            return label
    return BUCKETS[-1][1]


def items_summary(items_dir: Path, angles: tuple[str, ...] = ("backref", "truncation")) -> str:
    """Per angle and variant: how many main items, how many controls, and how big the *main* ones are.

    This is the yield report -- it says whether a generation run produced a usable set at all,
    which is otherwise only visible after paying for a run. The buckets deliberately count main
    items only: a control is a cut-down twin of one of them, so mixing the two would make the set
    look smaller-context than the run actually is.
    """
    labels = [label for _u, label in BUCKETS] + [UNSIZED]
    rows = [("angle", "variant", "main", "control", *labels)]
    missing: list[str] = []
    n_bad = 0
    for ang in angles:
        path = items_dir / f"{ang}.jsonl"
        if not path.exists():
            missing.append(ang)
            continue
        recs = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                n_bad += 1  # a truncated last line must not hide the yield of the whole file
                continue
            recs.append(rec if isinstance(rec, dict) else {})
        main: Counter = Counter()
        control: Counter = Counter()
        buckets: dict[str, Counter] = {}
        for r in recs:
            v = r.get("variant", "?")
            if r.get("control"):
                control[v] += 1
                continue
            main[v] += 1
            buckets.setdefault(v, Counter())[size_bucket(r.get("total_chars"))] += 1
        for v in sorted(set(main) | set(control)):
            b = buckets.get(v, Counter())
            rows.append((ang, v, str(main[v]), str(control[v]), *(str(b[label]) for label in labels)))
        rows.append((ang, "TOTAL", str(sum(main.values())), str(sum(control.values())),
                     *(str(sum(b.get(label, 0) for b in buckets.values())) for label in labels)))
    out = _table(rows) + "\nsize buckets count main items only (a control is a cut-down twin of one)"
    if n_bad:
        out += f"\n{n_bad} unparseable line(s) skipped"
    if missing:
        out += f"\nno items file for: {', '.join(missing)} (run `harness-uuid ask`)"
    return out


def _table(rows: list[tuple[str, ...]]) -> str:
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip() for r in rows)
