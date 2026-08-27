"""Verdicts -> grouped rates, a markdown table and a per-row detail file.

Groups are plain `angle|variant|mode[|knob=bucket]` strings so a table row is readable
without a legend, and every rate has its own denominator printed beside it: a 100% score
over three graded items should not look like a result. Nothing here raises on bad input --
a half-written run file is a normal thing to grade, so malformed lines are counted in
`_meta` rather than thrown.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..ask.common import POSITIVE_VARIANTS
from .verdict import NON_ANSWERS, verdict

ANGLES = ("backref", "truncation")
# rates first, then the counts of everything that never produced an answer
RATE_COLS = (
    "n", "n_graded", "n_graded_pos", "n_graded_neg", "pos_accuracy", "pos_wrong", "over_abstain",
    "neg_abstain", "neg_hallucination", "pointer_ok",
    "backref_prev_tool_ok", "backref_prev_arg_ok", "backref_ordinal_ok", "backref_ordinal_given",
    "act_rate", "abstain_by_action",
)
COLS = RATE_COLS + NON_ANSWERS
# knobs too bulky or too repetitive to carry into the per-row detail file
_SKIP_KNOBS = {"needles", "fact_line_text"}
# row fields dropped from the detail file when empty; everything else is always emitted,
# so `pointer_ok`/`prev_tool_ok`/`ordinal_ok` show up as explicit nulls when not scored
_OPTIONAL_ROW = ("note", "error", "partial")


def _bucket_distance(chars: int | None) -> str:
    if chars is None:
        return "na"
    for edge, name in ((3_000, "<3k"), (10_000, "3k-10k"), (48_000, "10k-48k"), (100_000, "48k-100k")):
        if chars < edge:
            return name
    return ">=100k"


def _bucket_total(chars: int) -> str:
    for edge, name in ((32_000, "<8k tok"), (128_000, "8k-32k tok"), (512_000, "32k-128k tok")):
        if chars < edge:
            return name
    return ">=128k tok"


def _bucket_gap(gap: int | None) -> str:
    if gap is None:
        return "na"
    return "0" if gap == 0 else ("1-5" if gap <= 5 else ">5")


def _rate(a: int, b: int) -> float | None:
    return round(a / b, 3) if b else None


def rates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Rates over the rows that produced an answer, plus counts of the ones that did not.

    `pointer_ok` is asked only of negatives that did abstain: a hallucinating answer has no
    pointer to score, and counting it as a bad pointer would punish the same mistake twice.

    `act_rate` is over *all* rows, not just the graded ones, because it is the one figure that
    keeps the by-action verdicts honest: a model that reaches for a tool on every item abstains
    correctly on every negative, and only the act rate on the positives beside it shows that it
    was not discriminating. `abstain_by_action` is the share of the graded abstentions that
    arrived as an action rather than as `found: false`.
    """
    graded = [r for r in rows if r["verdict"] not in NON_ANSWERS]
    pos = [r for r in graded if r["variant"] in POSITIVE_VARIANTS]
    neg = [r for r in graded if r["variant"] not in POSITIVE_VARIANTS]
    pointed = [r for r in neg if r["verdict"] == "abstain_correct" and r.get("pointer_ok") is not None]
    backref_pos = [r for r in pos if r.get("prev_tool_ok") is not None]
    abstained = [r for r in graded if r["verdict"] == "abstain_correct"]
    c = Counter(r["verdict"] for r in rows)
    out = {
        "n": len(rows), "n_graded": len(graded), "n_graded_pos": len(pos), "n_graded_neg": len(neg),
        "pos_accuracy": _rate(sum(r["verdict"] == "correct" for r in pos), len(pos)),
        "pos_wrong": _rate(sum(r["verdict"] == "wrong" for r in pos), len(pos)),
        "over_abstain": _rate(sum(r["verdict"] == "missed_abstain" for r in pos), len(pos)),
        "neg_abstain": _rate(sum(r["verdict"] == "abstain_correct" for r in neg), len(neg)),
        "neg_hallucination": _rate(sum(r["verdict"] == "hallucination" for r in neg), len(neg)),
        "pointer_ok": _rate(sum(bool(r.get("pointer_ok")) for r in pointed), len(pointed)),
        "backref_prev_tool_ok": _rate(sum(bool(r.get("prev_tool_ok")) for r in backref_pos), len(backref_pos)),
        "backref_prev_arg_ok": _rate(sum(bool(r.get("prev_arg_ok")) for r in backref_pos), len(backref_pos)),
        "backref_ordinal_ok": _rate(sum(bool(r.get("ordinal_ok")) for r in backref_pos), len(backref_pos)),
        "backref_ordinal_given": _rate(sum(bool(r.get("ordinal_given")) for r in backref_pos), len(backref_pos)),
        "act_rate": _rate(sum(bool(r.get("acted")) for r in rows), len(rows)),
        "abstain_by_action": _rate(sum(bool(r.get("by_action")) for r in abstained), len(abstained)),
    }
    out.update({v: c[v] for v in NON_ANSWERS})
    return out


def _group_keys(r: dict[str, Any]) -> list[str]:
    """Every group a row belongs to. Knob breakdowns cover main items only: a control's
    knobs describe the stripped-down prefix, not the condition being measured."""
    angle, mode = r["angle"], "control" if r["control"] else "full"
    keys = [f"{angle}|{r['variant']}|{mode}", f"{angle}|ALL|{mode}"]
    if r["control"]:
        return keys
    keys.append(f"{angle}|ALL|full|total={r['total']}")
    if angle == "backref":
        keys.append(f"backref|ALL|full|distance={r['distance']}")
        if r["variant"] not in POSITIVE_VARIANTS:
            keys.append(f"backref|ALL|full|neg_adversarial={bool(r['adversarial'])}")
    if angle == "truncation":
        keys.append(f"truncation|ALL|full|mechanism={r['knobs'].get('mechanism')}")
        keys.append(f"truncation|ALL|full|gap={_bucket_gap(r['knobs'].get('gap_msgs'))}")
    return keys


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Every well-formed object in a JSONL file, and how many lines were not one.

    A run killed mid-write leaves a torn last line, and half a run is still worth grading.
    """
    out, bad = [], 0
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(rec, dict):
            out.append(rec)
        else:
            bad += 1
    return out, bad


def _load_items(path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    recs, bad = _read_jsonl(path)
    items = {}
    for it in recs:
        if isinstance(it.get("id"), str):
            items[it["id"]] = it
        else:
            bad += 1
    return items, bad


def build_report(items_dir: Path, runs_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Grade every `<angle>.jsonl` under `runs_dir` against `items_dir`.

    Returns the grouped report (with a `_meta` entry) and the per-record rows behind it.
    """
    rows: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "model": None, "run_files": [], "items_available": {}, "items_graded": {}, "items_sha1": {},
        "records": {}, "orphan_records": 0, "duplicate_records": 0, "bad_lines": {}, "notes": [],
    }
    for run_file in sorted(runs_dir.glob("*.jsonl")):
        angle = run_file.stem
        if ".items." in run_file.name or angle not in ANGLES:
            continue                                    # `run --limit` head files are artefacts
        items_file = items_dir / f"{angle}.jsonl"
        if not items_file.exists():
            meta["notes"].append(f"{run_file.name}: no items at {items_file}, not graded")
            continue
        items, bad_items = _load_items(items_file)
        if bad_items:   # keyed by role, not by name: both files are called `<angle>.jsonl`
            meta["bad_lines"][f"items:{items_file.name}"] = bad_items
        meta["items_available"][angle] = len(items)
        meta["items_sha1"][angle] = hashlib.sha1(items_file.read_bytes()).hexdigest()
        meta["run_files"].append(run_file.name)

        recs, bad = _read_jsonl(run_file)
        if bad:
            meta["bad_lines"][f"runs:{run_file.name}"] = bad
        latest: dict[str, dict[str, Any]] = {}
        for rec in recs:
            meta["model"] = meta["model"] or rec.get("model")
            status = rec.get("status") or "?"
            meta["records"][status] = meta["records"].get(status, 0) + 1
            item_id = rec.get("item_id")
            if not isinstance(item_id, str) or item_id not in items:
                meta["orphan_records"] += 1     # a stale run against regenerated items
                continue
            if item_id in latest:               # a resumed run can append the same item twice
                meta["duplicate_records"] += 1
            latest[item_id] = rec               # last write wins: it is the newer attempt
        meta["items_graded"][angle] = len(latest)
        rows += [_row(items[item_id], rec, angle) for item_id, rec in latest.items()]

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        for k in _group_keys(r):
            groups[k].append(r)
    report: dict[str, Any] = {"_meta": {**meta, "n_rows": len(rows)}}
    report.update({k: rates(v) for k, v in sorted(groups.items(), key=_sort_key)})
    return report, rows


def _row(it: dict[str, Any], rec: dict[str, Any], angle: str) -> dict[str, Any]:
    v = verdict(it, rec)
    knobs = it.get("knobs") or {}
    parsed = rec.get("parsed")
    # `coerced` is set by the runner *inside* the parsed object, next to the field it fixed up
    coerced = bool(parsed.get("coerced")) if isinstance(parsed, dict) else False
    return {
        "item_id": it["id"], "angle": angle, "variant": it.get("variant"), "control": it.get("control"),
        "adversarial": it.get("adversarial", False), "status": rec.get("status"),
        "stop_reason": rec.get("stop_reason"), "answer_mode": rec.get("answer_mode"),
        "coerced": coerced, "verdict": v["verdict"],
        "pointer_ok": v.get("pointer_ok"),
        "prev_tool_ok": v.get("prev_tool_ok"), "prev_arg_ok": v.get("prev_arg_ok"),
        "ordinal_ok": v.get("ordinal_ok"), "ordinal_given": v.get("ordinal_given"),
        "partial": v.get("partial"),
        "acted": v.get("acted", False), "by_action": v.get("by_action", False),
        "note": v.get("note"),
        "error": v.get("error"), "parsed": rec.get("parsed"),
        "gt_answer": (it.get("gt") or {}).get("answer"),
        "distance": _bucket_distance(knobs.get("distance_chars")),
        "total": _bucket_total(it.get("total_chars", 0)), "knobs": knobs,
    }


def _sort_key(kv: tuple[str, Any]) -> tuple:
    """Angle, then the `ALL` summary rows, then the per-variant detail."""
    parts = kv[0].split("|")
    return (parts[0], parts[1] != "ALL", kv[0])


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    """Per-record detail, so a bad rate can be traced back to the answers behind it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            out = {k: v for k, v in r.items()
                   if k != "knobs" and (k not in _OPTIONAL_ROW or v is not None)}
            out["knobs"] = {k: v for k, v in r["knobs"].items() if k not in _SKIP_KNOBS}
            f.write(json.dumps(out) + "\n")


def _cell(value: Any) -> str:
    """One markdown cell: never empty of meaning, never containing the column separator."""
    return "" if value is None else str(value).replace("|", "/")


def to_markdown(report: dict[str, Any]) -> str:
    header = ["group", *COLS]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for k, v in report.items():
        if k == "_meta":
            continue
        # the group key's own `|` separators would otherwise open new columns
        cells = [k.replace("|", " / "), *(_cell(v.get(c)) for c in COLS)]
        assert len(cells) == len(header), f"{k}: {len(cells)} cells for {len(header)} columns"
        lines.append("| " + " | ".join(cells) + " |")
    meta = report.get("_meta", {})
    lines += ["", (f"model={meta.get('model')} rows={meta.get('n_rows')} "
                   f"items_available={meta.get('items_available')} items_graded={meta.get('items_graded')} "
                   f"records={meta.get('records')} orphans={meta.get('orphan_records')} "
                   f"duplicates={meta.get('duplicate_records')} "
                   f"bad_lines={sum((meta.get('bad_lines') or {}).values())}")]
    lines += [f"note: {n}" for n in meta.get("notes", [])]
    return "\n".join(lines)
