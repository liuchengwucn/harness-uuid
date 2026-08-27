from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..config import Settings
from ..fill import tools as ft
from ..fill.bash import BashCorpus
from ..skeleton.events import AnyEvent, BgIssue, Compact, Inject, Notify, Session, ToolCall, UserTurn
from . import templates as T

EDIT_SUFFIX = "  # reviewed"
MIN_EDIT_LINE = 10  # a shorter anchor line would be ambiguous inside a real file


class Summarizer(Protocol):
    def summarize(self, session: Session, messages_before: list[dict[str, Any]]) -> str: ...


@dataclass
class Rendered:
    """The API-format view of a session, plus back-references into it.

    `index` maps an event id to `[message index, block index]`. Two contracts:
      * events before a compaction boundary have **no entry** -- their messages were dropped
        from `messages`, so there is nothing to point at (the events survive in
        `session.events` for ground truth);
      * for a `ToolCall`/`BgIssue` the entry points at the *assistant* `tool_use` message
        (block 0); its `tool_result` is block 0 of the following user message.

    `chars_before[i]` is the cumulative rendered character count of messages `[0, i)`.
    """

    messages: list[dict[str, Any]]
    index: dict[str, list[int]] = field(default_factory=dict)
    chars_before: list[int] = field(default_factory=list)

    @property
    def total_chars(self) -> int:
        """Rendered size of the whole transcript (`chars_before[-1]` stops before the last message)."""
        return self.chars_before[-1] + _msg_chars(self.messages[-1]) if self.messages else 0


class Renderer:
    """Turn a sampled `Session` skeleton into Anthropic Messages, filling outputs from the corpus."""

    def __init__(self, st: Settings, bash: BashCorpus, summarizer: Summarizer | None = None):
        self.st, self.bash, self.summarizer = st, bash, summarizer

    # ---- public ---------------------------------------------------------------------------
    def render(self, session: Session) -> Rendered:
        """Render `session` to messages.

        MUTATES `session.events` in place: this is where the skeleton learns what the corpus
        actually produced. Filled in here are `ToolCall.full_text`/`shown_text`/`truncate`/
        `overflow`/`exit_code` (and real `args` for Edit), `BgIssue.output_text`/`exit_code`,
        `Notify.exit_code`, and `Compact.retained_files`/`retained_shown`/`summary_text`.
        `gen` serialises the session *after* rendering for exactly this reason.

        The clone on disk is never written to. Edits are kept in a per-render `overlay`
        (rel path -> current text) that shadows it for later Reads and Greps, so the session
        stays self-consistent while the corpus stays pristine and re-renderable.
        """
        rng = random.Random(session.seed ^ 0xC0FFEE)
        repo_dir = self.st.corpus_dir / "repos" / session.repo
        slug = f"-Users-dev-Projects-{session.repo}"
        msgs: list[dict[str, Any]] = []
        index: dict[str, list[int]] = {}
        overlay: dict[str, str] = {}
        for i, ev in enumerate(session.events):
            if isinstance(ev, UserTurn):
                self._user_text(msgs, ev.text, index, ev.id)
            elif isinstance(ev, ToolCall):
                self._tool_call(msgs, ev, repo_dir, slug, session, rng, index, overlay)
            elif isinstance(ev, BgIssue):
                out_file = T.output_file(self.st.tmp_root, slug, session.session_id, ev.shell_id)
                ev.output_text, ev.exit_code = self.bash.sample(session.repo, ev.command, rng)
                self._pair(
                    msgs,
                    ev.tool_use_id,
                    "Bash",
                    {"command": ev.command, "run_in_background": True},
                    T.BG_ISSUE.format(shell_id=ev.shell_id, output_file=out_file),
                    index,
                    ev.id,
                )
            elif isinstance(ev, Notify):
                if ev.issue_id:
                    ev.exit_code = session.by_id(ev.issue_id).exit_code
                out_file = T.output_file(self.st.tmp_root, slug, session.session_id, ev.shell_id)
                text = T.notify_text(ev.shell_id, ev.tool_use_id, out_file, ev.command, ev.exit_code)
                self._user_text(msgs, text, index, ev.id)
            elif isinstance(ev, Inject):
                self._user_text(msgs, ev.text, index, ev.id)
            elif isinstance(ev, Compact):
                self._compact(msgs, ev, repo_dir, slug, session, index, session.events[:i], overlay)
        chars_before, cum = [], 0
        for m in msgs:
            chars_before.append(cum)
            cum += _msg_chars(m)
        return Rendered(messages=msgs, index=index, chars_before=chars_before)

    # ---- helpers --------------------------------------------------------------------------
    def _compact(
        self,
        msgs: list[dict[str, Any]],
        ev: Compact,
        repo_dir: Path,
        slug: str,
        session: Session,
        index: dict[str, list[int]],
        before: list[AnyEvent],
        overlay: dict[str, str],
    ) -> None:
        if self.summarizer is None:
            raise RuntimeError("session has a Compact event but no summarizer configured")
        ev.retained_files = self._retained(before)
        ev.summary_text = self.summarizer.summarize(session, msgs)
        body = T.COMPACT_PREAMBLE + ev.summary_text + T.COMPACT_TAIL.format(
            transcript_path=T.transcript_path(self.st.projects_root, slug, session.session_id)
        )
        # everything before the boundary is dropped from the model's view; the pre-compaction
        # events stay in session.events so ground truth can still refer to them
        msgs.clear()
        index.clear()
        msgs.append({"role": "user", "content": [{"type": "text", "text": body}]})
        index[ev.id] = [0, 0]
        ev.retained_shown = {}
        for rel in ev.retained_files:
            lines, _ = ft.read_file(repo_dir, rel, overlay)  # re-read reflects edits so far
            shown = self._cap_lines(lines)
            ev.retained_shown[rel] = len(shown)
            content = ft.number_lines(shown) or T.NO_OUTPUT
            if len(shown) < len(lines):  # the re-read is capped exactly like a fresh Read
                content += "\n" + self._trunc_banner(session.repo, rel, shown, lines)
            msgs[0]["content"].append(
                {
                    "type": "text",
                    "text": T.COMPACT_FILE_REREAD.format(path=T.abs_path(session.repo, rel), content=content),
                }
            )

    def _cap_lines(self, lines: list[str]) -> list[str]:
        cap_chars = self.st.read_token_cap * self.st.chars_per_token
        out, n = [], 0
        for line in lines:
            n += _numbered_len(line)
            if n > cap_chars:
                break
            out.append(line)
        return out

    def _trunc_banner(self, repo: str, rel: str, shown: list[str], lines: list[str]) -> str:
        # the token estimate uses the same numbered-character basis as `_cap_lines`, so
        # shown/total/tokens/cap in the banner are all consistent with each other
        total_chars = sum(_numbered_len(line) for line in lines)
        return T.TRUNC_BANNER.format(
            path=T.abs_path(repo, rel),
            shown=len(shown),
            total=len(lines),
            tokens=int(total_chars / self.st.chars_per_token),
            cap=self.st.read_token_cap,
            next=len(shown) + 1,
        )

    def _retained(self, before: list[AnyEvent]) -> list[str]:
        seen: list[str] = []
        for ev in reversed(before):
            if isinstance(ev, ToolCall) and ev.tool == "Read" and ev.args["file_path"] not in seen:
                seen.append(ev.args["file_path"])
            if len(seen) >= self.st.retained_files:
                break
        return list(reversed(seen))

    def _edit_strings(
        self, repo_dir: Path, rel: str, rng: random.Random, overlay: Mapping[str, str]
    ) -> tuple[str, str] | None:
        """Pick a real line of the file *as it currently stands* to be the Edit's `old_string`.

        Preference order: unique, substantial, non-blank. Returns None when the file offers
        nothing usable (empty or all-tiny lines), leaving the sampler's placeholders alone.
        """
        try:
            lines, _ = ft.read_file(repo_dir, rel, overlay)
        except OSError:
            return None
        counts = Counter(lines)
        usable = [line for line in lines if len(line.strip()) >= MIN_EDIT_LINE]
        pool = [line for line in usable if counts[line] == 1] or usable
        if not pool:
            return None
        old = rng.choice(pool)
        return old, old + EDIT_SUFFIX

    def _apply_edit(self, overlay: dict[str, str], repo_dir: Path, rel: str, old: str, new: str) -> None:
        """Record the edited text in the overlay, replacing the first *whole line* equal to `old`.

        A plain `text.replace(old, new, 1)` is wrong here: `_edit_strings` guarantees the anchor
        is unique among lines, not as a substring, so a shallowly-indented anchor also occurs
        inside an earlier, deeper-indented line with the same trailing text -- and the substring
        form would silently edit that one instead.
        """
        _, text = ft.read_file(repo_dir, rel, overlay)
        lines = text.splitlines(keepends=True)
        for i, line in enumerate(lines):
            if line.rstrip("\r\n") == old:
                lines[i] = new + line[len(old) :]  # keep whatever line ending was there
                break
        overlay[rel] = "".join(lines)

    def _tool_call(
        self,
        msgs: list[dict[str, Any]],
        ev: ToolCall,
        repo_dir: Path,
        slug: str,
        session: Session,
        rng: random.Random,
        index: dict[str, list[int]],
        overlay: dict[str, str],
    ) -> None:
        cwd = T.repo_cwd(session.repo)
        if ev.tool == "Read":
            rel = ev.args["file_path"]
            # full_text is the *current* text (post-edit if any): facts and GT derive from it
            lines, ev.full_text = ft.read_file(repo_dir, rel, overlay)
            shown = self._cap_lines(lines)
            # empty for a 0-line file, or when the first line alone already busts the cap
            ev.shown_text = ft.number_lines(shown) or T.NO_OUTPUT
            extra = None
            if len(shown) < len(lines):
                ev.truncate = {"shown_lines": len(shown), "total_lines": len(lines)}
                extra = self._trunc_banner(session.repo, rel, shown, lines)
            inp = {"file_path": T.abs_path(session.repo, rel)}
            self._pair(msgs, ev.tool_use_id, "Read", inp, ev.shown_text, index, ev.id, extra)
        elif ev.tool == "Grep":
            ev.full_text = ev.shown_text = ft.grep(
                repo_dir,
                ev.args["pattern"],
                ev.args.get("output_mode", "files_with_matches"),
                display_root=cwd,
                overlay=overlay,
            )
            self._pair(msgs, ev.tool_use_id, "Grep", {**ev.args, "path": cwd}, ev.shown_text, index, ev.id)
        elif ev.tool == "Glob":
            ev.full_text = ev.shown_text = ft.glob(repo_dir, ev.args["pattern"], display_root=cwd)
            self._pair(msgs, ev.tool_use_id, "Glob", {**ev.args, "path": cwd}, ev.shown_text, index, ev.id)
        elif ev.tool == "Edit":
            rel = ev.args["file_path"]
            strings = self._edit_strings(repo_dir, rel, rng, overlay)
            if strings:
                # write back so the event model matches what the model was shown, and stage the
                # result so every later Read/Grep in this session sees the edited file
                ev.args["old_string"], ev.args["new_string"] = strings
                self._apply_edit(overlay, repo_dir, rel, *strings)
            path = T.abs_path(session.repo, rel)
            ev.full_text = ev.shown_text = ft.edit_result(path)
            self._pair(msgs, ev.tool_use_id, "Edit", {**ev.args, "file_path": path}, ev.shown_text, index, ev.id)
        elif ev.tool == "Bash":
            out, code = self.bash.sample(session.repo, ev.args["command"], rng)
            ev.full_text, ev.exit_code = out, code
            if len(out) > self.st.bash_persist_chars:
                path = T.persisted_path(self.st.projects_root, slug, session.session_id, ev.tool_use_id)
                ev.overflow = {"size_kb": round(len(out.encode()) / 1024, 1), "path": path}
                ev.shown_text = T.PERSISTED.format(
                    size_kb=ev.overflow["size_kb"],
                    path=path,
                    preview_kb=T.kb(self.st.preview_bytes),
                    preview=T.preview(out, self.st.preview_bytes),
                )
            else:
                ev.shown_text = out if out.strip() else T.NO_OUTPUT
            if code != 0:  # a persisted overflow still has to show its exit code
                ev.shown_text += T.EXIT_CODE.format(code=code)
            inp = {"command": ev.args["command"]}
            self._pair(msgs, ev.tool_use_id, "Bash", inp, ev.shown_text, index, ev.id, is_error=code != 0)
        else:
            raise ValueError(f"unknown tool {ev.tool!r}")

    @staticmethod
    def _pair(
        msgs: list[dict[str, Any]],
        tool_use_id: str,
        name: str,
        inp: dict[str, Any],
        result: str,
        index: dict[str, list[int]],
        eid: str,
        extra: str | None = None,
        is_error: bool = False,
    ) -> None:
        msgs.append(
            {"role": "assistant", "content": [{"type": "tool_use", "id": tool_use_id, "name": name, "input": inp}]}
        )
        block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tool_use_id, "content": result}
        if is_error:
            block["is_error"] = True
        blocks: list[dict[str, Any]] = [block]
        if extra:
            blocks.append({"type": "text", "text": extra})
        msgs.append({"role": "user", "content": blocks})
        index[eid] = [len(msgs) - 2, 0]

    @staticmethod
    def _user_text(msgs: list[dict[str, Any]], text: str, index: dict[str, list[int]], eid: str) -> None:
        if msgs and msgs[-1]["role"] == "user":
            msgs[-1]["content"].append({"type": "text", "text": text})
            index[eid] = [len(msgs) - 1, len(msgs[-1]["content"]) - 1]
        else:
            msgs.append({"role": "user", "content": [{"type": "text", "text": text}]})
            index[eid] = [len(msgs) - 1, 0]


def _numbered_len(line: str) -> int:
    return len(line) + 8  # 6-wide number + tab + newline


def _msg_chars(m: dict[str, Any]) -> int:
    n = 0
    for b in m["content"]:
        if b["type"] == "tool_use":
            n += len(json.dumps(b["input"]))
        elif b["type"] == "tool_result":
            n += len(b["content"]) if isinstance(b["content"], str) else sum(len(x.get("text", "")) for x in b["content"])
        else:
            n += len(b.get("text", ""))
    return n
