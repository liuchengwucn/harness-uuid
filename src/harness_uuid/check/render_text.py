"""Plain-text view of an item's messages, for eyeballing realism by hand.

This is a *reader's* rendering, not the wire format: block types are labelled, tool results are
tagged with the name of the tool they answer, and long blocks are elided in the middle. Nothing
here is what the model sees byte-for-byte -- `run` sends the JSON blocks that `build_prefix`
returns, and only the text inside them is reproduced below.
"""

from __future__ import annotations

import json
from typing import Any


def render_text(messages: list[dict[str, Any]], max_block: int = 1200, full: bool = False) -> str:
    """Human-readable view of API messages (for eyeballing realism; NOT what the model sees byte-for-byte).

    `full=True` disables the middle-elision, so the output is complete but can be megabytes.
    A `tool_result` names the tool it answers by resolving `tool_use_id` against the `tool_use`
    blocks seen earlier in the same list; an id whose call was cut away (a compaction boundary,
    a control subset) renders as `?`, which is itself worth seeing.
    """
    n = 0 if full else max_block
    names: dict[str, str] = {}
    out = []
    for i, m in enumerate(messages):
        out.append(f"\n===== [{i}] {m['role'].upper()} =====")
        for b in m["content"]:
            t = b.get("type")
            if t == "text":
                out.append(_clip(b["text"], n))
            elif t == "tool_use":
                if b.get("id"):
                    names[b["id"]] = b.get("name", "?")
                out.append(f"<tool_use name={b.get('name', '?')}> {json.dumps(b.get('input'))}")
            elif t == "tool_result":
                c = b.get("content")
                text = c if isinstance(c, str) else "\n".join(
                    x.get("text", "") for x in (c or []) if isinstance(x, dict)
                )
                name = names.get(b.get("tool_use_id", ""), "?")
                err = " is_error=true" if b.get("is_error") else ""
                out.append(f"<result name={name}{err}>\n{_clip(text, n)}\n</result>")
            else:
                out.append(f"<{t}> {json.dumps(b)[:200]}")
    return "\n".join(out)


def _clip(s: str, n: int) -> str:
    """Keep the head and the tail of a long block; `n <= 0` keeps everything.

    The tail is sliced from the front (`s[len(s) - k:]`), not with a negative index: at `n < 2`
    the tail length is 0 and `s[-0:]` would quietly return the whole string again.
    """
    if n <= 0 or len(s) <= n:
        return s
    k = n // 2
    return s[:k] + f"\n… [{len(s) - n} chars elided] …\n" + s[len(s) - k:]
