from __future__ import annotations

from pathlib import Path

from .reconstruct import SessionView


def _id_in_file(path: Path, tool_use_id: str) -> bool:
    needle = f'"id":"{tool_use_id}"'
    needle2 = f'"id": "{tool_use_id}"'
    with path.open(encoding="utf-8", errors="ignore") as f:
        for line in f:
            if needle in line or needle2 in line:
                return True
    return False


def classify_orphan(view: SessionView, tool_use_id: str) -> str:
    """Return 'external' | 'unknown' for a notification whose tool_use_id never appears in this file.

    Compaction-caused orphans are detected positionally in `stats.compute` and never reach here.
    """
    if view.first_record_session_id and view.session_id and view.first_record_session_id != view.session_id:
        return "external"  # resume seam: file starts with a record from an older session
    sub_dir = view.path.with_suffix("") / "subagents"
    if sub_dir.is_dir():
        for p in sub_dir.rglob("agent-*.jsonl"):
            if _id_in_file(p, tool_use_id):
                return "external"
    return "unknown"
