from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

def iter_records(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


@dataclass
class SessionView:
    """One session file's FULL transcript in API message format, with compaction positions recorded.

    This is not strictly what the model saw: after a compaction boundary the real context holds
    only the summary plus retained files, whereas `messages` keeps every message. Consumers that
    care about visibility (e.g. orphan classification) use `compact_at` to reason about it.
    """

    path: Path
    session_id: str | None
    messages: list[dict[str, Any]] = field(default_factory=list)
    # index in `messages` where each compaction summary landed, in order (empty if never compacted)
    compact_at: list[int] = field(default_factory=list)
    first_record_session_id: str | None = None
    attachment_types: dict[str, int] = field(default_factory=dict)


def _content_list(rec: dict[str, Any]) -> list[dict[str, Any]] | None:
    msg = rec.get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list) and all(isinstance(b, dict) for b in content):
        return content
    return None


def reconstruct(path: Path) -> SessionView:
    # The file's own session id is its name (<sessionId>.jsonl); record 0 may carry an older
    # session's id when the file was produced by `--resume`.
    view = SessionView(path=path, session_id=path.stem)
    pending_banners: list[str] = []
    last_assistant_key: tuple[str | None, str | None] | None = None
    for i, rec in enumerate(iter_records(path)):
        if i == 0:
            view.first_record_session_id = rec.get("sessionId")
        t = rec.get("type")
        if t == "attachment":
            att = rec.get("attachment") or {}
            at = att.get("type") or att.get("commandMode") or "unknown"
            view.attachment_types[at] = view.attachment_types.get(at, 0) + 1
            if at == "read_truncation_notice" and att.get("banner"):
                pending_banners.append(att["banner"])
            continue
        if t == "system" and rec.get("subtype") == "compact_boundary":
            view.compact_at.append(len(view.messages))  # summary message will land here
            continue
        if t not in ("user", "assistant"):
            continue
        content = _content_list(rec)
        if content is None:
            continue
        if t == "assistant":
            key = ((rec.get("message") or {}).get("id"), rec.get("requestId"))
            if (
                view.messages
                and view.messages[-1]["role"] == "assistant"
                and last_assistant_key == key
                and key != (None, None)
            ):
                view.messages[-1]["content"].extend(content)
            else:
                view.messages.append({"role": "assistant", "content": list(content)})
            last_assistant_key = key
        else:
            last_assistant_key = None
            blocks = list(content)
            if pending_banners:
                blocks.extend({"type": "text", "text": b} for b in pending_banners)
                pending_banners = []
            if view.messages and view.messages[-1]["role"] == "user":
                # consecutive user records (e.g. parallel tool results split on disk) -> one message
                view.messages[-1]["content"].extend(blocks)
            else:
                view.messages.append({"role": "user", "content": blocks})
    return view
