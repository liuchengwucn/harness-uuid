from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

OrphanCause = Literal["external", "compact"]


@dataclass(kw_only=True)
class Event:
    id: str
    kind: str


@dataclass(kw_only=True)
class UserTurn(Event):
    kind: str = "user"
    text: str


@dataclass(kw_only=True)
class ToolCall(Event):
    kind: str = "call"
    tool: str
    args: dict[str, Any]
    tool_use_id: str
    twin_of: str | None = None
    # filled by render: full output text and what the model saw
    full_text: str = ""
    shown_text: str = ""
    truncate: dict[str, Any] | None = None  # {"shown_lines", "total_lines"}
    overflow: dict[str, Any] | None = None  # {"size_kb", "path"}
    exit_code: int = 0  # Bash only
    ordinal: int = 0  # 1-based index among calls of the same tool


@dataclass(kw_only=True)
class BgIssue(Event):
    kind: str = "bg"
    shell_id: str
    command: str
    tool_use_id: str
    output_text: str = ""
    exit_code: int = 0
    ordinal: int = 0  # 1-based among Bash calls (sync + background)


@dataclass(kw_only=True)
class Notify(Event):
    kind: str = "notify"
    shell_id: str
    tool_use_id: str
    command: str
    exit_code: int
    orphan: bool = False
    orphan_cause: OrphanCause | None = None
    issue_id: str | None = None  # BgIssue event id when not external


@dataclass(kw_only=True)
class Compact(Event):
    kind: str = "compact"
    retained_files: list[str] = field(default_factory=list)
    retained_shown: dict[str, int] = field(default_factory=dict)  # rel path -> lines re-shown
    summary_text: str = ""
    covered_fact_ids: list[str] = field(default_factory=list)


@dataclass(kw_only=True)
class Inject(Event):
    kind: str = "inject"
    text: str


AnyEvent = UserTurn | ToolCall | BgIssue | Notify | Compact | Inject
KINDS = {"user": UserTurn, "call": ToolCall, "bg": BgIssue, "notify": Notify, "compact": Compact, "inject": Inject}


@dataclass
class Session:
    session_id: str
    seed: int
    repo: str
    events: list[AnyEvent]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "seed": self.seed,
            "repo": self.repo,
            "events": [asdict(e) for e in self.events],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Session":
        return cls(d["session_id"], d["seed"], d["repo"], [KINDS[e["kind"]](**e) for e in d["events"]])

    def by_id(self, eid: str) -> AnyEvent:
        return next(e for e in self.events if e.id == eid)

    def index_of(self, eid: str) -> int:
        return next(i for i, e in enumerate(self.events) if e.id == eid)

    def compact_index(self) -> int | None:
        return next((i for i, e in enumerate(self.events) if e.kind == "compact"), None)
