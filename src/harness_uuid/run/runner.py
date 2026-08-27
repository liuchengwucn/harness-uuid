"""Ask one model every item's question and record what it answered.

The runner is deliberately thin: it replays the exact prefix `ask` recorded (`build_prefix`),
appends nothing of its own, and stores the raw reply next to the parsed JSON object so `grade`
can be re-run without paying for the API again. Four things make that affordable and safe:

* **the session is the unit of work** -- `concurrency` sessions are in flight, and the items of
  one session are asked sequentially in ascending `cut`. Each prompt is then an extension of the
  one before it, which is what the cache lookback can actually match, and only the sessions
  being worked on are held in memory (they are 3-14 MB each).
* **resume** -- every item is one JSONL record keyed by `item_id`; a re-run reads the output
  file first and only asks for what is missing, so an interrupted run costs nothing twice. A
  kill mid-write can leave a truncated tail line: it is ignored, sealed with a newline, and the
  item it belonged to is simply asked again.
* **prompt caching** -- the last *prefix* block of a main item carries the cache breakpoint (the
  question block is the volatile tail), so the next item of the session re-reads the cached
  prefix instead of paying for it again. Control items are far too short to be worth caching.
* **a compat ladder** -- Anthropic-shaped endpoints that are not Anthropic reject structured
  outputs, or `cache_control`, or both. Two rejections in a row of the same shape latch the
  runner onto the plainer one, so a persistent incompatibility is paid for twice rather than
  once per item, while a single flaky 400 does not silently downgrade the whole run.

`max_tokens` is one budget for thinking *and* the answer: a model that reasons adaptively can
spend most of it before writing a character, and no `thinking` block is configured here on
purpose (recent models pick a sensible default, and some endpoints reject an explicit one). A
reply that ran out mid-thought is recorded as `truncated` rather than scored, so a budget that
is too small shows up as a count in the run summary instead of as a low accuracy.

A worker never raises: every failure becomes a record (`api_error`, `load_error`,
`bad_request`, `skipped_too_long`), because an item with no record would be asked again on
every resume forever. An answer is only `parsed` when the reply contains a JSON object with a
boolean `found`; everything else (prose, tool-call markup, a truncated object) is recorded
verbatim with `parsed: null` for the grader to count as a format error.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import anthropic

from ..ask.common import ANSWER_SCHEMA, Item, LoadedSession, build_prefix
from ..config import Settings, supports_effort
from ..render.templates import SYSTEM_PROMPT
from .tools_schema import TOOLS

log = logging.getLogger(__name__)

MAX_TOKENS = 16384              # the answer is small, but a reasoning model spends first
REQUEST_TIMEOUT = 600           # a 1M-token prompt is slow to upload and slower to read
CLAUDE_LIMIT = 1_000_000
COMPAT_LIMIT = 128_000          # unknown third-party endpoint: assume the common ceiling
CONTEXT_LIMITS = {"claude-haiku-4-5": 200_000}  # id prefix -> window; everything else falls back
CONTEXT_HEADROOM = 0.9          # the reply, the system prompt and the tools also cost tokens
CACHE_MARK = {"type": "ephemeral"}
# request shapes, most capable first; the ladder only ever steps down
MODES = ("structured", "plain", "plain_no_cache")
LATCH_AFTER = 2                 # rejections in a row before a shape is given up on
# $ per million tokens (input, output), from the claude-api pricing reference (cached
# 2026-06-24). The estimate is deliberately rough: the >200K-token long-context premium some
# models charge is ignored, so a run of very large prompts costs somewhat more than reported.
PRICES = {
    "claude-opus-5": (5.0, 25.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-haiku-4-5": (1.0, 5.0),
}
CACHE_READ_FACTOR = 0.1         # cache hits bill at a tenth of the input price
CACHE_WRITE_FACTOR = 1.25       # writing the cache costs a quarter more than plain input
TOKEN_KEYS = ("input", "output", "cache_read", "cache_write")
POLL_SECONDS = 0.2              # how often the writer re-checks whether the workers are alive


def known_context_limit(model: str) -> int | None:
    """The model's window if this file knows it, else None -- the caller must then be told."""
    for prefix, limit in CONTEXT_LIMITS.items():
        if model.startswith(prefix):
            return limit
    return CLAUDE_LIMIT if model.startswith("claude-") else None


def default_context_limit(model: str) -> int:
    return known_context_limit(model) or COMPAT_LIMIT


# a guessed window that is too small does not fail, it silently drops the *longest* items --
# exactly the ones a long-context set exists to ask. Past this share of the file, `run` stops
# and asks for `--context-limit` instead of quietly measuring something narrower.
MAX_SILENT_SKIP = 0.05


def oversize_share(items: list[Item], limit: int, st: Settings) -> tuple[int, int]:
    """How many of `items` exceed `limit`, and how many there are."""
    over = sum(1 for it in items
               if estimate_tokens(it.total_chars, st) > limit * CONTEXT_HEADROOM)
    return over, len(items)


def estimate_tokens(chars: int, st: Settings) -> int:
    return int(chars / st.chars_per_token)


def extract_json(text: str | None) -> Any | None:
    """Last JSON object in `text` that looks like an answer, else the first object at all.

    Tolerates prose and code fences by trying `raw_decode` from every `{`. A model that thinks
    out loud may state a draft answer and then correct it, so the *last* object carrying a
    boolean `found` is the one it stands by.
    """
    if not text:
        return None
    decoder = json.JSONDecoder()
    first: Any | None = None
    answer: Any | None = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])  # ignores any trailing prose
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            if isinstance(obj.get("found"), bool):
                answer = obj
            elif first is None:
                first = obj
    return answer if answer is not None else first


def parse_answer(text: str | None) -> dict[str, Any] | None:
    """The answer object, or None when the reply holds nothing usable as one.

    `found` must really be a boolean -- that is what makes an object an answer rather than
    debris. `answer`/`pointer` are coerced to text when the model returns a number or a list
    instead of a string; `coerced` records that so a grader can tell it apart from compliance.
    """
    obj = extract_json(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("found"), bool):
        return None
    out = dict(obj)
    coerced = False
    for key in ("answer", "pointer"):
        value = out.get(key)
        if key in out and value is not None and not isinstance(value, str):
            out[key] = json.dumps(value) if isinstance(value, (list, dict)) else str(value)
            coerced = True
    if coerced:
        out["coerced"] = True
    return out


def estimate_cost(model: str, stats: dict[str, int]) -> float | None:
    """Rough dollar cost of a run; None for a model with no published price here."""
    price = next((p for prefix, p in PRICES.items() if model.startswith(prefix)), None)
    if price is None:
        return None
    per_in, per_out = price
    billed = (
        stats.get("input_tokens", 0) * per_in
        + stats.get("cache_read_tokens", 0) * per_in * CACHE_READ_FACTOR
        + stats.get("cache_write_tokens", 0) * per_in * CACHE_WRITE_FACTOR
        + stats.get("output_tokens", 0) * per_out
    )
    return billed / 1_000_000


def summary_line(model: str, stats: dict[str, int]) -> str:
    """One human-readable line per angle: what happened, what it cost."""
    modes = {k.removeprefix("mode_"): v for k, v in stats.items() if k.startswith("mode_")}
    if stats.get("tool_use"):
        modes["tool_use"] = stats["tool_use"]  # how the replies came back, not a status of its own
    tokens = {k.removesuffix("_tokens"): v for k, v in stats.items() if k.endswith("_tokens")}
    statuses = {
        k: v for k, v in stats.items()
        if k not in ("n_items", "n_done_before", "tool_use")
        and not k.startswith("mode_")
        and not k.endswith("_tokens")
    }
    parts = [
        f"{stats.get('n_items', 0)} items ({stats.get('n_done_before', 0)} already done)",
        _kv(statuses) or "nothing to do",
    ]
    if modes:
        parts.append("modes: " + _kv(modes))
    parts.append("tokens: " + _kv(tokens))
    cost = estimate_cost(model, stats)
    if cost is not None:
        parts.append(f"~${cost:.2f}" if cost >= 0.01 else f"~${cost:.4f}")
    return " | ".join(parts)


def _kv(d: dict[str, int]) -> str:
    return " ".join(f"{k}={v}" for k, v in sorted(d.items()))


def _add_cache(msgs: list[dict[str, Any]]) -> None:
    """Mark the last block *before* the question, so every item of a session shares one prefix."""
    if len(msgs[-1]["content"]) >= 2:
        msgs[-1]["content"][-2]["cache_control"] = dict(CACHE_MARK)
    elif len(msgs) >= 2:
        msgs[-2]["content"][-1]["cache_control"] = dict(CACHE_MARK)


def _strip_cache(msgs: list[dict[str, Any]]) -> None:
    for m in msgs:
        for b in m["content"]:
            b.pop("cache_control", None)


def _usage(resp: Any) -> dict[str, int]:
    u = getattr(resp, "usage", None)
    return {
        "input": _field(u, "input_tokens"),
        "output": _field(u, "output_tokens"),
        "cache_read": _field(u, "cache_read_input_tokens"),
        "cache_write": _field(u, "cache_creation_input_tokens"),
    }


def _field(usage: Any, name: str) -> int:
    """Compatible endpoints omit the cache counters entirely, and may report them as null."""
    return int(getattr(usage, name, 0) or 0)


def _record(item: Item, fields: dict[str, Any]) -> dict[str, Any]:
    """Identity every record carries; the grader still joins on `item_id` alone."""
    return {
        "item_id": item.id,
        "angle": item.angle,
        "variant": item.variant,
        "control": item.control,
        **fields,
    }


def _needs_newline(path: Path) -> bool:
    """True when a previous run was killed mid-write and left an unterminated line."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as fh:
        fh.seek(-1, 2)
        return fh.read(1) != b"\n"


class Runner:
    """One model, one items file at a time. Safe to interrupt: progress is on disk."""

    def __init__(
        self,
        st: Settings,
        model: str,
        effort: str | None = None,
        concurrency: int = 4,
        context_limit: int | None = None,
        max_tokens: int = MAX_TOKENS,
        client: Any | None = None,
    ):
        self.st = st
        self.model = model
        self.effort = effort
        self.concurrency = max(1, concurrency)
        self.context_limit = context_limit or default_context_limit(model)
        self.max_tokens = max_tokens
        self.client = client or anthropic.Anthropic(max_retries=5, timeout=REQUEST_TIMEOUT)
        self.calls = 0                  # API requests made this process
        self._entry = MODES[0]          # rung every new item starts at
        self._rejects: Counter[str] = Counter()   # consecutive 400s per shape
        self._lock = threading.Lock()
        self._stop = threading.Event()  # set on abort: in-flight sessions stop asking

    def run_file(self, items_path: Path, out_path: Path) -> dict[str, int]:
        self._stop.clear()  # a Runner reused after an aborted angle must not start already stopped
        done = self._done(out_path)
        items = [Item(**json.loads(line)) for line in items_path.read_text().splitlines() if line.strip()]
        todo = [it for it in items if it.id not in done]
        groups: dict[str, list[Item]] = {}
        for it in todo:
            groups.setdefault(it.session_id, []).append(it)
        for group in groups.values():
            # ascending prefix length: every prompt extends the one cached before it
            group.sort(key=lambda it: (it.cut, it.id))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._seal(out_path)
        stats: Counter[str] = Counter({f"{k}_tokens": 0 for k in TOKEN_KEYS})
        records: queue.Queue[dict[str, Any]] = queue.Queue()
        pool = ThreadPoolExecutor(self.concurrency)
        futures: list[Future[None]] = []
        written, clean = 0, False
        with out_path.open("a") as f:
            try:
                futures = [pool.submit(self._session, sid, group, records) for sid, group in groups.items()]
                while written < len(todo):
                    try:
                        rec = records.get(timeout=POLL_SECONDS)
                    except queue.Empty:
                        if all(fut.done() for fut in futures):
                            # nothing is left alive to answer, but a record can have landed
                            # between the timeout and this check
                            written += self._drain(f, stats, records)
                            break
                        continue
                    self._write(f, stats, rec)
                    written += 1
                clean = True
            finally:
                # on KeyboardInterrupt or any error: stop the sessions that are mid-flight, drop
                # the queued ones instead of blocking on them, and write every answer that has
                # already reached the queue. Whatever reached the file stays valid and resumable;
                # an item still in flight simply has no record yet and is asked again next run.
                if not clean:
                    self._stop.set()
                pool.shutdown(wait=clean, cancel_futures=not clean)
                written += self._drain(f, stats, records)
        for fut in futures:
            if fut.done() and not fut.cancelled() and fut.exception() is not None:
                log.error("a session worker crashed: %r", fut.exception())
        if written < len(todo):
            log.error("%d of %d items produced no record; re-run to retry them", len(todo) - written, len(todo))
        return {"n_items": len(items), "n_done_before": len(done), **dict(sorted(stats.items()))}

    # ---- writing & resume -------------------------------------------------------------------
    @staticmethod
    def _done(out_path: Path) -> set[str]:
        """Item ids already recorded, so a resumed run never asks for them twice."""
        done: set[str] = set()
        if not out_path.exists():
            return done
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)["item_id"])
            except (json.JSONDecodeError, KeyError):
                log.warning("ignoring unreadable record in %s: %r", out_path, line[:120])
        return done

    @staticmethod
    def _seal(out_path: Path) -> None:
        """Terminate a half-written tail line so the next record cannot be glued onto it."""
        if _needs_newline(out_path):
            log.warning("%s ends mid-record (interrupted run); sealing it", out_path)
            with out_path.open("a") as f:
                f.write("\n")

    def _drain(self, f: Any, stats: Counter[str], records: "queue.Queue[dict[str, Any]]") -> int:
        """Write what is already queued without waiting for more. An answer is paid for once."""
        written = 0
        while True:
            try:
                rec = records.get_nowait()
            except queue.Empty:
                return written
            self._write(f, stats, rec)
            written += 1

    def _write(self, f: Any, stats: Counter[str], rec: dict[str, Any]) -> None:
        """Append one record and fold it into the run summary. Called from one thread only."""
        f.write(json.dumps(rec) + "\n")
        f.flush()
        stats[rec["status"]] += 1
        if rec.get("answer_mode"):
            stats[f"mode_{rec['answer_mode']}"] += 1
        if rec.get("tool_calls"):
            stats["tool_use"] += 1
        usage = rec.get("usage", {})
        for key in TOKEN_KEYS:
            stats[f"{key}_tokens"] += usage.get(key, 0)

    # ---- work units -------------------------------------------------------------------------
    def _session(self, session_id: str, items: list[Item], out: "queue.Queue[dict[str, Any]]") -> None:
        """One session: load it once, ask its items in order, then let it go.

        Never raises and always emits exactly one record per item -- an item with no record
        would be re-asked by every future resume.
        """
        todo: list[Item] = []
        handled: set[str] = set()
        try:
            for it in items:
                est = estimate_tokens(it.total_chars, self.st)
                if est > self.context_limit * CONTEXT_HEADROOM:
                    out.put(_record(it, {"status": "skipped_too_long", "est_tokens": est}))
                    handled.add(it.id)
                else:
                    todo.append(it)
            if not todo:
                return  # nothing to ask, so the session is never even read off disk
            ls = LoadedSession.load(self.st.sessions_dir / f"{session_id}.json")
        except Exception as e:  # one unreadable session (or one bad item) must not cost the run
            log.error("session %s could not be prepared: %r", session_id, e)
            for it in items:
                if it.id not in handled:
                    out.put(_record(it, {"status": "load_error", "error": repr(e)}))
            return
        for it in todo:
            if self._stop.is_set():
                return  # aborting: the rest keep their place in the queue for the next run
            out.put(self._one(it, ls))

    def _one(self, it: Item, ls: LoadedSession) -> dict[str, Any]:
        try:
            return self._ask(it, ls)
        except Exception as e:  # the last line of defence: an item always gets a record
            log.exception("item %s failed unexpectedly", it.id)
            return _record(it, {"status": "api_error", "error": repr(e)})

    def _ask(self, it: Item, ls: LoadedSession) -> dict[str, Any]:
        msgs = build_prefix(ls, it)  # a deep copy: annotating it in place is safe
        if not it.control:
            _add_cache(msgs)         # a control prefix is below the cacheable minimum
        last: str | None = None
        for mode in MODES[self._first_rung() :]:
            if mode == "plain_no_cache":
                _strip_cache(msgs)
            t0 = time.monotonic()
            try:
                resp = self._create(mode, msgs)
            except anthropic.BadRequestError as e:
                last = f"{mode}: {e.message}"
                self._reject(mode, e.message)
                continue  # the shape, not the content: try a plainer request
            except anthropic.APIConnectionError as e:  # covers APITimeoutError
                return _record(it, {"status": "api_error", "answer_mode": mode, "error": repr(e)})
            except anthropic.APIStatusError as e:
                return _record(it, {"status": "api_error", "answer_mode": mode,
                                    "error": f"{e.status_code}: {e.message}"})
            self._accept(mode)
            return self._answer(it, resp, mode, time.monotonic() - t0)
        return _record(it, {"status": "bad_request", "error": last})

    def _create(self, mode: str, msgs: list[dict[str, Any]]) -> Any:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            tools=TOOLS,                    # the replayed history is full of tool blocks
            tool_choice={"type": "none"},   # ...but this turn is a question, not work
            messages=msgs,
        )
        output_config: dict[str, Any] = {}
        if mode == "structured":
            output_config["format"] = {"type": "json_schema", "schema": ANSWER_SCHEMA}
        if self.effort and supports_effort(self.model):
            output_config["effort"] = self.effort  # valid on its own, without a format
        if output_config:
            kwargs["output_config"] = output_config
        with self._lock:
            self.calls += 1
        return self.client.messages.create(**kwargs)

    # ---- the compat ladder ------------------------------------------------------------------
    def _first_rung(self) -> int:
        with self._lock:
            return MODES.index(self._entry)

    def _reject(self, mode: str, why: str) -> None:
        """Give a shape up only after two rejections in a row: one 400 can be a fluke."""
        with self._lock:
            self._rejects[mode] += 1
            seen = self._rejects[mode]
            latch = (
                seen >= LATCH_AFTER
                and mode != MODES[-1]
                and MODES.index(mode) >= MODES.index(self._entry)
            )
            if latch:
                self._entry = MODES[MODES.index(mode) + 1]
                latched_to = self._entry
        log.warning("request rejected in %s mode (%d in a row): %s", mode, seen, why)
        if latch:
            log.warning("endpoint rejected %s twice in a row; every later item now starts at %s",
                        mode, latched_to)

    def _accept(self, mode: str) -> None:
        """A shape that worked is not on strike any more."""
        with self._lock:
            self._rejects[mode] = 0

    # ---- reading a reply --------------------------------------------------------------------
    def _answer(self, it: Item, resp: Any, mode: str, seconds: float) -> dict[str, Any]:
        """Turn one reply into a record. Never retries: a bad answer is a result, not an error."""
        blocks = list(getattr(resp, "content", None) or [])
        text = "".join(b.text for b in blocks if b.type == "text")
        tool_calls = [{"name": b.name, "input": b.input} for b in blocks if b.type == "tool_use"]
        stop = getattr(resp, "stop_reason", None)
        # an endpoint that ignores `tool_choice: none` answers with work instead of an answer;
        # that is the measurement, so it is recorded rather than re-asked
        parsed = None if tool_calls else parse_answer(text)
        # a reply that spent its budget on tool calls answered the wrong question, it was not cut off
        truncated = stop == "max_tokens" and parsed is None and not tool_calls
        answer_mode = mode
        if mode == "structured" and parsed is None and not tool_calls and not truncated:
            answer_mode = "structured_unparsed"  # the schema was accepted and then not honoured
        rec = _record(it, {
            # `truncated` is the budget's fault, not the model's: grading excludes it rather
            # than scoring it as a wrong or badly formatted answer
            "status": "refusal" if stop == "refusal" else "truncated" if truncated else "ok",
            "model": getattr(resp, "model", self.model),
            "stop_reason": stop,
            "answer_mode": answer_mode,
            "raw": text,
            "parsed": parsed,
            "seconds": round(seconds, 1),
            "usage": _usage(resp),
        })
        if tool_calls:
            rec["tool_calls"] = tool_calls
        return rec
