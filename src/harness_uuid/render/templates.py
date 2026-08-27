"""Verbatim harness wrappers, transcribed from real Claude Code sessions in the local corpus."""

from __future__ import annotations

from ..fill.bash import synthetic_cwd

# Background Bash issuance (tool_result content)
BG_ISSUE = (
    "Command running in background with ID: {shell_id}. Output is being written to: {output_file}.\n"
    "You will be notified when it completes. To check interim output, use Read on that file path."
)

# Background completion notification (user text message)
NOTIFY = (
    "<task-notification>\n<task-id>{shell_id}</task-id>\n<tool-use-id>{tool_use_id}</tool-use-id>\n"
    "<output-file>{output_file}</output-file>\n<status>{status}</status>\n"
    '<summary>Background command "{description}" {verb} {tail}</summary>\n</task-notification>'
)

# Read truncation banner (text block after the tool_result)
TRUNC_BANNER = (
    "[Truncated: PARTIAL view — {path}: showing lines 1-{shown} of {total} total ({tokens} tokens, cap {cap}). "
    "Call Read with offset={next} limit={shown} for the next page, or Grep to find a specific section. "
    "Do NOT answer from this page alone if the answer may be further in the file.]"
)

# Persisted large output (tool_result content)
PERSISTED = (
    "<persisted-output>\nOutput too large ({size_kb}KB). Full output saved to: {path}\n\n"
    "Preview (first {preview_kb}KB):\n{preview}\n...\n</persisted-output>"
)

# Bash trailer for a non-zero exit, appended to whatever the model was shown
EXIT_CODE = "\nExit code {code}"
# tool_result content may never be empty: the API rejects it
NO_OUTPUT = "(no output)"

# Compaction summary (user text message)
COMPACT_PREAMBLE = (
    "This session is being continued from a previous conversation that ran out of context. "
    "The summary below covers the earlier portion of the conversation.\n\nSummary:\n"
)
COMPACT_TAIL = (
    "\n\nIf you need specific details from before compaction (like exact code snippets, error messages, "
    "or content you generated), read the full transcript at: {transcript_path}\n"
    "Continue the conversation from where it left off without asking the user any further questions."
)
COMPACT_FILE_REREAD = 'Called the Read tool with the following input: {{"file_path": "{path}"}}\nResult:\n{content}'

SYSTEM_PROMPT = (
    "You are Claude Code, Anthropic's official CLI for Claude. You are an interactive agent that helps users "
    "with software engineering tasks. Use the tools available to you to inspect the repository and answer precisely."
)


def repo_cwd(repo: str) -> str:
    """The absolute path the synthetic session pretends to be working in."""
    return synthetic_cwd(repo)


def abs_path(repo: str, rel: str) -> str:
    """Repo-relative path (what the event model stores) -> what the model actually sees."""
    return f"{repo_cwd(repo)}/{rel}"


def output_file(tmp_root: str, slug: str, session_id: str, shell_id: str) -> str:
    return f"{tmp_root}/{slug}/{session_id}/tasks/{shell_id}.output"


def persisted_path(projects_root: str, slug: str, session_id: str, tool_use_id: str) -> str:
    return f"{projects_root}/{slug}/{session_id}/tool-results/{tool_use_id}.txt"


def transcript_path(projects_root: str, slug: str, session_id: str) -> str:
    return f"{projects_root}/{slug}/{session_id}.jsonl"


def notify_text(shell_id: str, tool_use_id: str, out_file: str, description: str, exit_code: int) -> str:
    ok = exit_code == 0
    return NOTIFY.format(
        shell_id=shell_id,
        tool_use_id=tool_use_id,
        output_file=out_file,
        status="completed" if ok else "failed",
        description=description,
        verb="completed" if ok else "failed",
        tail=f"(exit code {exit_code})" if ok else f"with exit code {exit_code}",
    )


def kb(nbytes: float) -> str:
    """`2048 -> "2"`, `1536 -> "1.5"` -- so the wrappers never say "first 2.0KB"."""
    return f"{nbytes / 1024:g}"


def preview(text: str, nbytes: int) -> str:
    # cut on a byte budget, then drop the partial character the cut may have left behind
    head = text.encode("utf-8")[:nbytes].decode("utf-8", errors="ignore")
    return "\n".join("> " + line for line in head.splitlines())
