from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence

TOOLS = ("Read", "Grep", "Glob", "Bash", "Edit")
KEY_ARG = {"Read": "file_path", "Edit": "file_path", "Write": "file_path", "Bash": "command", "Glob": "pattern", "Grep": "pattern"}
RE_BG_ISSUE = re.compile(r"Command running in background with ID: ([A-Za-z0-9]{6,})")
# Boundary-guarded: a notification block without a <tool-use-id> must never swallow the next block.
_NOT_END = r"(?:(?!</task-notification>).)*?"
RE_NOTIFY = re.compile(
    rf"<task-notification>{_NOT_END}<tool-use-id>([^<]+)</tool-use-id>{_NOT_END}</task-notification>", re.S
)
RE_NOTIFY_BLOCK = re.compile(rf"<task-notification>({_NOT_END})</task-notification>", re.S)
RE_TRUNC = re.compile(r"\[Truncated: PARTIAL view")
RE_PERSIST = re.compile(r"<persisted-output>\s*Output too large \(([\d.]+)KB\)")
RE_INJECT = re.compile(r"<system-reminder>", re.I)


def tool_name(tool: str) -> str:
    return tool if tool in TOOLS else "Other"


def block_text(block: dict[str, Any]) -> str:
    if block.get("type") == "text":
        return block.get("text") or ""
    if block.get("type") == "tool_result":
        c = block.get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            return "\n".join(b.get("text", "") for b in c if isinstance(b, dict))
    return ""


def message_chars(msg: dict[str, Any]) -> int:
    n = 0
    for b in msg["content"]:
        if b.get("type") == "tool_use":
            n += len(str(b.get("input")))
        else:
            n += len(block_text(b))
    return n


@dataclass
class SessionStats:
    n_calls: int = 0
    tool_counts: Counter = field(default_factory=Counter)
    transitions: Counter = field(default_factory=Counter)  # (from, to)
    n_assistant_with_tools: int = 0
    n_parallel: int = 0
    # all calls belonging to a repeated-signature group, including the first occurrence
    twin_calls: int = 0
    max_twin: int = 0
    result_chars: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    n_bg_issue: int = 0
    notify_distance_msgs: list[int] = field(default_factory=list)
    notify_distance_chars: list[int] = field(default_factory=list)
    # (message index, tool_use_id, cause): cause is "compact" when the issuing tool_use was
    # dropped by a compaction boundary, None when the id was simply never seen in this file
    notify_orphans: list[tuple[int, str, str | None]] = field(default_factory=list)
    n_notify: int = 0
    n_notify_no_id: int = 0  # notification blocks carrying no <tool-use-id> (progress events, bg shells)
    n_reads: int = 0
    n_bash: int = 0
    n_trunc: int = 0
    n_persist: int = 0
    persisted_kb: list[float] = field(default_factory=list)
    n_inject: int = 0
    n_messages: int = 0


def compute(messages: list[dict[str, Any]], compact_at: Sequence[int] = ()) -> SessionStats:
    s = SessionStats()
    s.n_messages = len(messages)
    id_to_tool: dict[str, str] = {}
    id_to_pos: dict[str, tuple[int, int]] = {}  # tool_use_id -> (msg index, cum chars before msg)
    sig_counter: Counter = Counter()
    prev_tool: str | None = None
    cum = 0
    for mi, msg in enumerate(messages):
        if msg["role"] == "assistant":
            uses = [b for b in msg["content"] if b.get("type") == "tool_use"]
            if uses:
                s.n_assistant_with_tools += 1
                if len(uses) > 1:
                    s.n_parallel += 1
            for b in uses:
                name = tool_name(b.get("name", ""))
                s.n_calls += 1
                s.tool_counts[name] += 1
                if prev_tool is not None:
                    s.transitions[(prev_tool, name)] += 1
                prev_tool = name
                if name == "Read":
                    s.n_reads += 1
                if name == "Bash":
                    s.n_bash += 1
                inp = b.get("input") or {}
                k = KEY_ARG.get(b.get("name", ""))
                sig = (name, str(inp.get(k))[:200] if k else str(sorted(inp.items()))[:200])
                sig_counter[sig] += 1
                tid = b.get("id")
                if tid:  # malformed blocks without an id must not register a "" key
                    id_to_tool[tid] = name
                    id_to_pos[tid] = (mi, cum)
        else:
            for b in msg["content"]:
                txt = block_text(b)
                if b.get("type") == "tool_result":
                    name = id_to_tool.get(b.get("tool_use_id", ""), "Other")
                    s.result_chars[name].append(len(txt))
                    if RE_BG_ISSUE.search(txt):
                        s.n_bg_issue += 1
                    m = RE_PERSIST.search(txt)
                    if m:
                        s.n_persist += 1
                        s.persisted_kb.append(float(m.group(1)))
                if RE_TRUNC.search(txt):
                    s.n_trunc += 1
                if b.get("type") == "text" and RE_INJECT.search(txt):
                    s.n_inject += 1
                for m in RE_NOTIFY.finditer(txt):
                    s.n_notify += 1
                    tid = m.group(1).strip()
                    if tid not in id_to_pos:
                        s.notify_orphans.append((mi, tid, None))
                        continue
                    pmi, pcum = id_to_pos[tid]
                    if any(pmi < c <= mi for c in compact_at):
                        # compaction dropped the issuing tool_use: the model can no longer see it
                        s.notify_orphans.append((mi, tid, "compact"))
                        continue
                    s.notify_distance_msgs.append(mi - pmi)
                    s.notify_distance_chars.append(cum - pcum)
                for body in RE_NOTIFY_BLOCK.findall(txt):
                    if "<tool-use-id>" not in body:
                        s.n_notify_no_id += 1
        cum += message_chars(msg)
    for sig, c in sig_counter.items():
        if c > 1:
            s.twin_calls += c
            s.max_twin = max(s.max_twin, c)
    return s


def transition_matrix(counter: Counter) -> dict[str, dict[str, float]]:
    rows: dict[str, Counter] = defaultdict(Counter)
    for (a, b), c in counter.items():
        rows[a][b] += c
    return {a: {b: c / sum(row.values()) for b, c in row.items()} for a, row in rows.items()}
