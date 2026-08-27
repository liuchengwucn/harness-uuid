from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .orphans import classify_orphan
from .reconstruct import reconstruct
from .stats import TOOLS, compute, transition_matrix

MAX_VALUES = 5000


def _emp(values: list, rng: random.Random) -> dict[str, Any]:
    vals = list(values)
    if len(vals) > MAX_VALUES:
        vals = rng.sample(vals, MAX_VALUES)
    return {"n": len(values), "values": sorted(vals)}


def main_session_files(projects_dir: Path) -> Iterable[Path]:
    # Fixed depth: subagent sidecars live deeper (<project>/<sessionId>/subagents/agent-*.jsonl)
    # and are therefore already excluded by this glob.
    return sorted(projects_dir.glob("*/*.jsonl"))


def build_distributions(projects_dir: Path, seed: int = 0) -> dict[str, Any]:
    rng = random.Random(seed)
    calls, max_twin, compact_pos = [], [], []
    tool_counts, transitions = Counter(), Counter()
    result_chars: dict[str, list[int]] = {t: [] for t in TOOLS}
    result_chars["Other"] = []
    nd_msgs, nd_chars, persisted_kb = [], [], []
    tot = Counter()
    orphan_causes = Counter()
    attachments = Counter()
    n_sessions = n_sessions_with_calls = n_compact = n_files_skipped = 0
    for path in main_session_files(projects_dir):
        try:
            view = reconstruct(path)
            if not view.messages:
                continue
            n_sessions += 1
            s = compute(view.messages, view.compact_at)
            tool_counts.update(s.tool_counts)
            transitions.update(s.transitions)
            for k, v in s.result_chars.items():
                result_chars.setdefault(k, []).extend(v)
            # the sampler models *working* sessions: zero-call sessions skew both shape distributions
            if s.n_calls:
                n_sessions_with_calls += 1
                calls.append(s.n_calls)
                max_twin.append(s.max_twin)
            nd_msgs.extend(s.notify_distance_msgs)
            nd_chars.extend(s.notify_distance_chars)
            persisted_kb.extend(s.persisted_kb)
            for key in ("n_calls", "n_assistant_with_tools", "n_parallel", "twin_calls", "n_bg_issue", "n_notify",
                        "n_notify_no_id", "n_reads", "n_bash", "n_trunc", "n_persist", "n_inject", "n_messages"):
                tot[key] += getattr(s, key)
            attachments.update(view.attachment_types)
            if view.compact_at:
                n_compact += 1
                compact_pos.extend(c / max(1, len(view.messages)) for c in view.compact_at)
            for _mi, tid, cause in s.notify_orphans:
                orphan_causes[cause or classify_orphan(view, tid)] += 1
        except OSError:
            n_files_skipped += 1

    def per_msg(c: float) -> float:
        return 1000.0 * c / max(1, tot["n_messages"])
    return {
        "n_sessions": n_sessions,
        "n_sessions_with_calls": n_sessions_with_calls,
        "n_files_skipped": n_files_skipped,
        "calls_per_session": _emp(calls, rng),
        "tool_share": {t: tool_counts[t] / max(1, tot["n_calls"]) for t in list(TOOLS) + ["Other"]},
        "tool_transitions": transition_matrix(transitions),
        "parallel_ratio": tot["n_parallel"] / max(1, tot["n_assistant_with_tools"]),
        "twin_rate": tot["twin_calls"] / max(1, tot["n_calls"]),
        "max_twin_per_session": _emp(max_twin, rng),
        "result_chars": {k: _emp(v, rng) for k, v in result_chars.items()},
        "bg_per_1000_calls": 1000.0 * tot["n_bg_issue"] / max(1, tot["n_calls"]),
        "notify_distance_msgs": _emp(nd_msgs, rng),
        "notify_distance_chars": _emp(nd_chars, rng),
        "orphan_rate": (tot["n_notify"] - len(nd_msgs)) / max(1, tot["n_notify"]),
        "orphan_causes": dict(orphan_causes),
        "notify_no_id_share": tot["n_notify_no_id"] / max(1, tot["n_notify"] + tot["n_notify_no_id"]),
        "truncate_per_1000_reads": 1000.0 * tot["n_trunc"] / max(1, tot["n_reads"]),
        "overflow_per_1000_bash": 1000.0 * tot["n_persist"] / max(1, tot["n_bash"]),
        "persisted_min_kb": min(persisted_kb) if persisted_kb else 0.0,
        "compact_session_ratio": n_compact / max(1, n_sessions),
        "compact_rel_position": _emp(compact_pos, rng),
        "inject_per_1000_msgs": {k: per_msg(v) for k, v in attachments.items()},
        "system_reminder_per_1000_msgs": per_msg(tot["n_inject"]),
    }


def write_distributions(projects_dir: Path, out: Path) -> dict[str, Any]:
    dist = build_distributions(projects_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dist, indent=1))
    return dist
