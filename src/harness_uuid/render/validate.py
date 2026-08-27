from __future__ import annotations

from typing import Any


def _is_empty(block: dict[str, Any]) -> bool:
    kind = block.get("type")
    if kind == "text":
        return not block.get("text")
    if kind == "tool_result":
        c = block.get("content")
        return c == "" or c == [] or c is None
    return False


def _blocks(message: Any) -> list[Any]:
    """The block list of a message, or `[]` for anything malformed (already reported)."""
    if isinstance(message, dict) and isinstance(message.get("content"), list):
        return message["content"]
    return []


def validate(messages: list[dict[str, Any]]) -> list[str]:
    """Return a list of violations of Anthropic Messages structural rules (empty = OK).

    Never raises, for any input: a malformed message is reported, not thrown, so a caller can
    log every problem in a batch instead of dying on the first one.
    """
    errs: list[str] = []
    if not messages:
        return ["empty"]
    if not isinstance(messages[0], dict) or messages[0].get("role") != "user":
        errs.append("first message must be user")
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            errs.append(f"{i}: message must be a dict, got {type(m).__name__}")
            continue
        if "content" not in m:
            errs.append(f"{i}: missing content key")
            continue
        if not isinstance(m["content"], list):
            errs.append(f"{i}: content must be a list of blocks, got {type(m['content']).__name__}")
            continue
        prev_role = messages[i - 1].get("role") if i and isinstance(messages[i - 1], dict) else None
        if i and m.get("role") == prev_role:
            errs.append(f"{i}: consecutive {m.get('role')} messages")
        if not m["content"]:
            errs.append(f"{i}: empty content")
        for j, b in enumerate(m["content"]):
            if not isinstance(b, dict):
                errs.append(f"{i}.{j}: block must be a dict, got {type(b).__name__}")
                continue
            if "type" not in b:
                errs.append(f"{i}.{j}: block missing type")
            if _is_empty(b):
                errs.append(f"{i}.{j}: empty {b['type']} block")
            if b.get("type") == "tool_use" and not isinstance(b.get("input"), dict):
                errs.append(f"{i}.{j}: tool_use input must be a dict, got {type(b.get('input')).__name__}")
        blocks = [b for b in m["content"] if isinstance(b, dict)]
        if m.get("role") == "assistant":
            for j, b in enumerate(blocks):
                if b.get("type") == "tool_result":
                    errs.append(f"{i}.{j}: tool_result block in an assistant message")
            uses = [b.get("id") for b in blocks if b.get("type") == "tool_use"]
            if uses:
                nxt = messages[i + 1] if i + 1 < len(messages) else None
                nxt_blocks = _blocks(nxt)
                if not nxt_blocks or not isinstance(nxt, dict) or nxt.get("role") != "user":
                    errs.append(f"{i}: tool_use without following user message")
                else:
                    results = [b.get("tool_use_id") for b in nxt_blocks if isinstance(b, dict) and b.get("type") == "tool_result"]
                    if set(results) != set(uses):
                        errs.append(f"{i}: tool_result ids {results} != tool_use ids {uses}")
                    first_other = next(
                        (k for k, b in enumerate(nxt_blocks) if not isinstance(b, dict) or b.get("type") != "tool_result"),
                        len(nxt_blocks),
                    )
                    if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in nxt_blocks[first_other:]):
                        errs.append(f"{i + 1}: tool_result blocks must come first")
        else:
            for b in blocks:
                if b.get("type") == "tool_result":
                    prev = messages[i - 1] if i else None
                    known = {x.get("id") for x in _blocks(prev) if isinstance(x, dict)}
                    prev_is_assistant = isinstance(prev, dict) and prev.get("role") == "assistant"
                    if not prev_is_assistant or b.get("tool_use_id") not in known:
                        errs.append(f"{i}: orphan tool_result {b.get('tool_use_id')}")
    return errs
