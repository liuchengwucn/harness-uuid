from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

TOOLS = ["Read", "Grep", "Glob", "Bash", "Edit"]


class Empirical:
    def __init__(self, values: list[float], fallback: list[float]):
        self.values = values or fallback

    def sample(self, rng: random.Random) -> float:
        return rng.choice(self.values)

    def quantile(self, q: float) -> float:
        if not self.values:
            return float("nan")
        v = sorted(self.values)
        return v[min(len(v) - 1, int(q * len(v)))]


class Distributions:
    """Wraps distributions.json; every accessor has a fallback so the sampler runs even without calib."""

    def __init__(self, d: dict[str, Any]):
        self.d = d

        def _emp(key: str, fb: list[float]) -> Empirical:
            return Empirical(list(d.get(key, {}).get("values", [])), fb)

        self.calls_per_session = _emp("calls_per_session", [12, 20, 26, 40, 60, 117])
        self.notify_distance_msgs = _emp("notify_distance_msgs", [2, 3, 4, 6, 10, 20, 40, 80])
        self.max_twin = _emp("max_twin_per_session", [1, 2, 4, 8, 16])
        # NOTE: pools every boundary of every compacted session
        # (heavily-compacted sessions contribute more values)
        self.compact_rel_position = _emp("compact_rel_position", [0.4, 0.5, 0.6, 0.7])
        self.twin_rate = float(d.get("twin_rate", 0.47))
        self.parallel_ratio = float(d.get("parallel_ratio", 0.05))
        self.bg_per_1000_calls = float(d.get("bg_per_1000_calls", 20.0))
        self.compact_session_ratio = float(d.get("compact_session_ratio", 0.1))
        share = d.get("tool_share") or {}
        self.tool_share = {t: float(share.get(t, 0.0)) for t in TOOLS}
        if sum(self.tool_share.values()) == 0:
            self.tool_share = {"Read": 0.4, "Grep": 0.15, "Glob": 0.1, "Bash": 0.25, "Edit": 0.1}
        self.transitions = d.get("tool_transitions") or {}
        inj = d.get("inject_per_1000_msgs") or {}
        self.inject_per_1000 = {
            k: float(v)
            for k, v in inj.items()
            if k in ("date_change", "hook_additional_context", "task_reminder")
        }
        self.system_reminder_per_1000 = float(d.get("system_reminder_per_1000_msgs", 30.0))

    @classmethod
    def load(cls, path: Path | None) -> "Distributions":
        if path and path.exists():
            return cls(json.loads(path.read_text()))
        return cls({})

    def next_tool(self, prev: str | None, rng: random.Random) -> str:
        row = self.transitions.get(prev, {}) if prev else {}
        row = {t: float(p) for t, p in row.items() if t in TOOLS}
        # a row can exist yet carry no mass on the modelled tools (e.g. it only
        # transitions to "Other"); rng.choices would raise on all-zero weights
        if sum(row.values()) <= 0:
            row = self.tool_share
        tools, probs = zip(*row.items())
        return rng.choices(tools, weights=probs, k=1)[0]
