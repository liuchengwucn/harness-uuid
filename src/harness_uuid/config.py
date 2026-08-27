from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROJECTS_DIR = Path.home() / ".claude" / "projects"  # where Claude Code keeps transcripts
ANTHROPIC_PATH = "/anthropic"  # path prefix under which OpenAI-shaped gateways serve Messages
log = logging.getLogger(__name__)


def load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """Minimal .env loader: KEY=VALUE lines, no export, no quotes handling beyond stripping."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def map_compat_env() -> None:
    """Let a provider-neutral `.env` (`API_KEY`/`BASE_URL`/`MODEL_NAME`) drive the Anthropic SDK.

    Only fills in Anthropic-named variables that are *not* already set, so a real
    `ANTHROPIC_API_KEY`/`ANTHROPIC_BASE_URL` always wins. DeepSeek serves its
    Anthropic-compatible Messages API under the `/anthropic` path while `BASE_URL` may point
    at the OpenAI-compatible root, so that suffix is appended for deepseek *hosts* (matched on
    the hostname, never the path, so a URL that already carries the suffix is left alone).
    """
    if os.environ.get("API_KEY") and not os.environ.get("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = os.environ["API_KEY"]
    base = os.environ.get("BASE_URL")
    if base and not os.environ.get("ANTHROPIC_BASE_URL"):
        base = base.rstrip("/")
        host = urlsplit(base).hostname or ""
        if "deepseek" in host and not base.endswith(ANTHROPIC_PATH):
            base += ANTHROPIC_PATH
        os.environ["ANTHROPIC_BASE_URL"] = base


@dataclass
class Settings:
    projects_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("HARNESS_UUID_PROJECTS_DIR", DEFAULT_PROJECTS_DIR))
    )
    corpus_dir: Path = REPO_ROOT / "corpus"
    calib_path: Path = REPO_ROOT / "calib" / "distributions.json"
    data_dir: Path = REPO_ROOT / "data"

    # harness thresholds (Claude Code behaviour we emulate)
    read_token_cap: int = 25_000          # Read truncates when estimated tokens exceed this
    chars_per_token: float = 3.5          # rough estimate used everywhere we need tokens
    bash_persist_chars: int = 30_000      # Bash output above this is persisted to a file
    preview_bytes: int = 2048             # <persisted-output> preview size
    retained_files: int = 5               # files re-read after compaction

    # LLM used inside the generator (compact summaries)
    summary_model: str = "claude-sonnet-5"
    verify_model: str = "claude-haiku-4-5"
    # `MODEL_NAME` in .env (a compatible endpoint usually serves exactly one model) overrides
    # both roles above; without it the Claude defaults stand. Applied by `get_settings`.
    default_model: str | None = field(default_factory=lambda: os.environ.get("MODEL_NAME") or None)

    # fake harness paths used inside synthetic sessions
    tmp_root: str = "/tmp/claude-501"
    projects_root: str = "/Users/dev/.claude/projects"

    @property
    def sessions_dir(self) -> Path:
        return self.data_dir / "sessions"

    @property
    def items_dir(self) -> Path:
        return self.data_dir / "items"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"


# `output_config.effort` is rejected by haiku 4.5, sonnet 4.5 and the older opus 4 ids, so it
# is opt-in per model rather than assumed from the family name. Shared by every caller that
# builds an `output_config`, so one wrong guess cannot fail requests in only half the pipeline.
EFFORT_MODELS = ("claude-opus-5", "claude-sonnet-5", "claude-opus-4-7", "claude-opus-4-8")


def supports_effort(model: str) -> bool:
    return model.startswith(EFFORT_MODELS)


def model_slug(model: str) -> str:
    """A model id as one path segment.

    Namespaced ids (`vendor/model-name`) are common on compatible gateways and would otherwise
    silently nest the run under a vendor directory, which `grade` would then not find. Every
    command that turns a model id into a path goes through here, so the two always agree.
    """
    return model.replace("/", "_")


def get_settings() -> Settings:
    load_dotenv()
    map_compat_env()
    st = Settings()
    if st.default_model:
        # one compatible endpoint usually serves one model, so both judge roles collapse onto
        # it -- the coverage vote stops being two independent opinions and must be read as such
        log.warning(
            "MODEL_NAME=%s overrides both summary_model and verify_model: fact coverage will be "
            "judged single-judge, not by two independent models",
            st.default_model,
        )
        st.summary_model = st.verify_model = st.default_model
    return st
