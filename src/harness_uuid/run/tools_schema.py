"""Tool declarations for replayed transcripts.

Every `tool_use` block the renderer emits names one of these tools, so any request that
replays a session has to declare them or the API rejects the history. Keep the properties in
sync with `render/materialize.py`: Read (file_path), Bash (command, run_in_background),
Grep (pattern, output_mode, path), Glob (pattern, path), Edit (file_path, old_string,
new_string).
"""

from __future__ import annotations

TOOLS = [
    {
        "name": "Read",
        "description": (
            "Reads a file from the local filesystem. Returns up to 2000 lines with line numbers; "
            "use offset/limit to page through large files."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Absolute path to the file"},
                "offset": {"type": "integer", "description": "1-based line to start from"},
                "limit": {"type": "integer", "description": "Number of lines to read"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "Bash",
        "description": (
            "Executes a bash command. Set run_in_background to run long commands; a notification "
            "arrives when they finish."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "description": {"type": "string"},
                "timeout": {"type": "integer"},
                "run_in_background": {"type": "boolean"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "Grep",
        "description": "Search file contents with a regex. output_mode: files_with_matches (default) or content.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "glob": {"type": "string"},
                "output_mode": {"type": "string", "enum": ["files_with_matches", "content", "count"]},
                "-n": {"type": "boolean"},
                "-i": {"type": "boolean"},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "Glob",
        "description": "Find files by glob pattern, sorted by path.",
        "input_schema": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
            "required": ["pattern"],
        },
    },
    {
        "name": "Edit",
        "description": "Exact string replacement in a file. The file must have been read first.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "replace_all": {"type": "boolean"},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
    },
]
