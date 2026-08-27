"""Compaction summary + fact-coverage judgement.

The summary is written **blind**: the model never sees the fact list, so it cannot be nudged
into mentioning exactly the things we will later ask about. Coverage is then judged from the
summary text alone -- by two models when `summary_model` and `verify_model` differ, otherwise
by one (`judge_mode` in the cache record says which). A fact is `covered` only when every
voter says yes and `lost` only when every voter says no; `disagree` (voters split) and
`unknown` (a voter's answer was unusable) are recorded but must never be used as ground truth.

Everything is cached on disk under `data/cache/summaries/<hash>.json`, so re-running `gen` with
the same seed costs no API calls. The two halves of a record are keyed separately: the file
name is `cache_key` (what the *summary* depends on) and the record carries a `judgement_key`
(what the *vote* depends on). Re-tuning a vote prompt therefore re-judges cached summaries
instead of throwing away hundreds of expensive summary calls.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import anthropic

from ..ask.facts import pre_compact_facts
from ..config import Settings, supports_effort
from ..run.tools_schema import TOOLS
from ..skeleton.events import Compact, Session
from .templates import SYSTEM_PROMPT

log = logging.getLogger(__name__)

SUMMARY_PROMPT = """Your task is to create a detailed summary of the conversation so far, paying close attention to the user's explicit requests and your previous actions. This summary will replace the earlier conversation, so it must capture everything needed to continue the work.

Write the summary with exactly these nine numbered sections, in this order, using this exact heading text:
1. Primary Request and Intent:
2. Key Technical Concepts:
3. Files and Code Sections:
4. Errors and fixes:
5. Problem Solving:
6. All user messages:
7. Pending Tasks:
8. Current Work:
9. Optional Next Step:

Be specific about file paths, commands run, and results observed, but write as a natural summary — do not paste tool outputs verbatim and do not list every tool call. Output only the summary text."""

VERIFY_PROMPT = """Below is a summary of an earlier conversation, followed by a list of questions. For each question decide whether the summary alone contains enough information to answer it with the given expected answer. Answer strictly from the summary; do not use outside knowledge or guess.

<summary>
{summary}
</summary>

Questions:
{questions}
"""

# `notes` is declared first on purpose: the model fills the object in property order, so it
# reasons per question *before* committing to the id list. Judging with no room to reason
# collapses to "no" for everything -- measured: a summary that states an exit code verbatim was
# still voted `lost` under a JSON-only prompt, and `covered` under this one.
VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "one line per question id: 'id: yes/no because <quote from the summary>'",
        },
        "answerable": {
            "type": "array",
            "items": {"type": "string"},
            "description": "ids of questions answerable from the summary",
        },
    },
    "required": ["notes", "answerable"],
    "additionalProperties": False,
}
# only used on endpoints that do not honour `output_config` (see `_vote_once`)
VERIFY_JSON_HINT = (
    "First, for each id, write one short line justifying yes or no by quoting the relevant part of "
    'the summary. Then end your reply with ONLY a JSON object of the form {"answerable": ["id", ...]} '
    "listing the ids that are answerable."
)

PROMPT_VERSION = "2"                                # bump to invalidate every cached judgement
SUMMARY_SENTINEL = "1. Primary Request and Intent"  # a summary that lacks it is not a summary
VOTE_CHUNK = 120                                    # questions per vote request
MAX_VOTE_FACTS = 100                                # sampled per session, so one chunk per voter
FACT_KINDS = ("def_line", "test_status", "exit_code")
# Only `def_line` facts carry a file path, so only they can land on the retained side of a
# compaction; a `test_status`/`exit_code` fact about a re-read file is not a thing that exists.
# Enumerating the impossible combinations would warn about them on every single session.
ACHIEVABLE_STRATA = [("def_line", True), *((kind, False) for kind in FACT_KINDS)]
SUMMARY_TOKENS = 8000
MAX_SUMMARY_TOKENS = 16_000  # ceiling for the one retry a truncated summary is worth
VOTE_TOKENS = 16000     # reasoning-style models spend a lot before the JSON object
MAX_SPLIT_DEPTH = 2     # halvings allowed when a chunk still overruns the token budget
RE_VERDICT = re.compile(r"^[\s:\-\u2013\u2014*]*(yes|no)\b", re.I)  # what follows a fact id in prose
RE_ORDINAL = re.compile(r"^\d+[.)]\s*")  # numbered lists: "1. c1: Yes", "2) c2: No"


class _Truncated(Exception):
    """The reply hit `max_tokens`: this chunk is too big to be judged in one answer."""


def _sha(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cache_key(messages: list[dict[str, Any]], summary_model: str) -> str:
    """Record file name: everything the *summary* depends on, and nothing else."""
    return _sha(
        {
            "messages": messages,
            "summary_model": summary_model,
            "prompt_version": PROMPT_VERSION,
            "summary_prompt": SUMMARY_PROMPT,
            "system_prompt": SYSTEM_PROMPT,
        }
    )


def judgement_key(facts: list[dict[str, Any]], verify_model: str, judge_mode: str) -> str:
    """Everything the *coverage vote* depends on, including the exact questions asked.

    Stored in the record; a mismatch re-judges the cached summary rather than mixing verdicts
    from two prompt generations in one file.
    """
    return _sha(
        {
            "prompt_version": PROMPT_VERSION,
            "verify_prompt": VERIFY_PROMPT,
            "verify_schema": VERIFY_SCHEMA,
            "verify_hint": VERIFY_JSON_HINT,
            "verify_model": verify_model,
            "judge_mode": judge_mode,
            "vote_chunk": VOTE_CHUNK,
            "max_vote_facts": MAX_VOTE_FACTS,
            "vote_tokens": VOTE_TOKENS,  # a different budget can truncate a different answer
            "facts": [[f["id"], f["question"], f["answer"]] for f in facts],
        }
    )


def _chunks(seq: list[Any], n: int) -> list[list[Any]]:
    return [seq[i : i + n] for i in range(0, len(seq), n)]


def _write_cache(path: Path, rec: dict[str, Any]) -> None:
    """Atomic: a crash mid-write must not leave a half-parsed record to be trusted later."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, path)


def _strata(facts: list[dict[str, Any]], retained: set[str]) -> dict[tuple[str, bool], list[dict[str, Any]]]:
    """Group facts by kind x whether their file was re-read after the compaction."""
    out: dict[tuple[str, bool], list[dict[str, Any]]] = {}
    for f in facts:
        out.setdefault((f["kind"], f["meta"].get("path") in retained), []).append(f)
    return out


def empty_strata(facts: list[dict[str, Any]], retained: set[str]) -> list[str]:
    """Achievable strata this session contributes nothing to (a thin-coverage warning).

    The one that matters is `def_line/retained`: without it there is no D1 *recoverable*
    signal, only facts that are plainly gone.
    """
    have = _strata(facts, retained)
    return [f"{k}/{'retained' if r else 'dropped'}" for k, r in ACHIEVABLE_STRATA if not have.get((k, r))]


def sample_facts(
    facts: list[dict[str, Any]], session: Session, retained: set[str], limit: int = MAX_VOTE_FACTS
) -> list[dict[str, Any]]:
    """Deterministically sample <= `limit` facts, stratified by kind x file-survived-compaction.

    Round-robin over strata keeps every kind represented no matter how lopsided the session
    is (exit codes vastly outnumber def lines), and the shuffle is seeded from the session so
    re-running `gen` picks the same facts. Pure and quiet: it also runs on cache hits, where
    it decides whether a stored judgement still applies.
    """
    strata = _strata(facts, retained)
    rng = random.Random(session.seed)
    pools = []
    for key in sorted(strata):
        pool = list(strata[key])
        rng.shuffle(pool)
        pools.append(pool)
    out: list[dict[str, Any]] = []
    while len(out) < limit and any(pools):
        for pool in pools:
            if pool:
                out.append(pool.pop())
                if len(out) >= limit:
                    break
    return sorted(out, key=lambda f: f["id"])


def _merge_votes(facts: list[dict[str, Any]], votes: list[dict[str, bool]]) -> dict[str, str]:
    """Unanimous yes -> covered, unanimous no -> lost, split -> disagree, incomplete -> unknown.

    A voter that could not answer for a fact simply has no entry for it; that fact is
    `unknown` and is excluded downstream. With no voters at all everything is `unknown` --
    never `covered`, which vacuous `all()` would otherwise produce.
    """
    out = {}
    for f in facts:
        vals = [v[f["id"]] for v in votes if f["id"] in v]
        if not vals or len(vals) < len(votes):
            out[f["id"]] = "unknown"
        elif all(vals):
            out[f["id"]] = "covered"
        elif not any(vals):
            out[f["id"]] = "lost"
        else:
            out[f["id"]] = "disagree"
    return out


def _parse_ids(text: str | None) -> set[str] | None:
    """Pull `answerable` out of the first JSON object in `text`, tolerating prose around it.

    `None` means the answer was not usable at all -- distinct from a well-formed empty vote,
    which is a real "nothing is covered" opinion.
    """
    if text:
        decoder = json.JSONDecoder()
        for i, ch in enumerate(text):
            if ch != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(text[i:])  # ignores any trailing prose
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "answerable" in obj:
                return {x for x in obj["answerable"] or [] if isinstance(x, str)}
    log.warning("coverage vote returned no usable JSON: %r", (text or "")[:120])
    return None


def _id_labels(ids: set[str]) -> dict[str, str]:
    """Labels a voter may plausibly use -> fact id.

    Models routinely shorten `b00002:exit` to `b00002`, so the event-id prefix is accepted as
    a label, but only where it names exactly one fact in the chunk: a Read event contributing
    five `def_line` facts would otherwise turn one verdict line into five.
    """
    labels = {i: i for i in ids}
    counts = Counter(i.split(":", 1)[0] for i in ids)
    for i in ids:
        prefix = i.split(":", 1)[0]
        if counts[prefix] == 1:
            labels.setdefault(prefix, i)
    return labels


def _parse_prose_verdicts(text: str | None, known_ids: set[str]) -> dict[str, bool] | None:
    """Salvage `<fact id>: Yes|No ...` lines when the voter answered in prose.

    The verdicts we can read are exactly the ones returned: a fact whose line is missing or
    ambiguous is simply absent, so it ends up `unknown` rather than silently counted as a no.
    Returns None when not a single known id was found -- that is not an answer at all.
    """
    if not text or not known_ids:
        return None
    labels = _id_labels(set(known_ids))
    ordered = sorted(labels, key=len, reverse=True)  # prefer the fully written id
    out: dict[str, bool] = {}
    for raw in text.splitlines():
        line = RE_ORDINAL.sub("", raw.strip().lstrip("-*•> \t"), count=1)
        # quotes and backticks wrap ids as often as bold does; the tail is discarded anyway
        line = line.replace("**", "").replace("`", "").replace('"', "").replace("'", "").strip()
        if line[:3].lower() == "id=":
            line = line[3:]
        label = next((x for x in ordered if line.startswith(x)), None)
        if label is None:
            continue
        m = RE_VERDICT.match(line[len(label) :])
        if m:
            out[labels[label]] = m.group(1).lower() == "yes"
    return out or None


def _textify(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten tool_use/tool_result blocks to text, for endpoints that reject replayed tools."""
    out = []
    for m in msgs:
        blocks = []
        for b in m["content"]:
            if b["type"] == "tool_use":
                blocks.append({"type": "text", "text": f"[tool_use {b['name']}] {json.dumps(b['input'])}"})
            elif b["type"] == "tool_result":
                c = b["content"]
                text = c if isinstance(c, str) else "".join(x.get("text", "") for x in c)
                blocks.append({"type": "text", "text": f"[tool_result] {text}"})
            else:
                blocks.append(dict(b))
        out.append({"role": m["role"], "content": blocks})
    return out


def _append_prompt(msgs: list[dict[str, Any]]) -> None:
    """Append the summary request in place, merging into a trailing user message if there is one."""
    block = {"type": "text", "text": SUMMARY_PROMPT}
    if msgs and msgs[-1]["role"] == "user":
        msgs[-1]["content"].append(block)
    else:
        msgs.append({"role": "user", "content": [block]})


class LLMSummarizer:
    """Blind summary + coverage judgement, cached on disk."""

    def __init__(self, st: Settings, client: Any | None = None):
        self.st = st
        self.client = client or anthropic.Anthropic(max_retries=5)
        self.cache = st.cache_dir / "summaries"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.last_coverage: dict[str, dict[str, str]] = {}  # session_id -> fact_id -> covered|lost|disagree|unknown
        self.calls = 0                                      # API requests made this process
        self.single_judge = st.summary_model == st.verify_model
        self.judge_mode = "single-judge" if self.single_judge else "two-judge"
        if self.single_judge:
            log.warning(
                "summary_model == verify_model (%s): coverage is judged single-judge, so "
                "`covered` reflects one model's opinion, not an agreement between two",
                st.summary_model,
            )
        # compat state, remembered process-wide so a failing request shape is paid for once
        self._summary_mode: str | None = None               # native | no_tool_choice | textified
        self._stream = True
        self._vote_plain = False                            # endpoint rejects structured outputs
        self._vote_modes: list[str] = []

    # ---- public ---------------------------------------------------------------------------
    def summarize(self, session: Session, messages_before: list[dict[str, Any]]) -> str:
        path = self.cache / f"{cache_key(messages_before, self.st.summary_model)}.json"
        rec: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
        if "summary" not in rec:
            summary, mode = self._summary(session, messages_before)
            rec = {"summary": summary, "mode": mode}
            _write_cache(path, rec)
        # events before the compaction are already rendered here, so their full_text is populated
        facts = [f.to_dict() for f in pre_compact_facts(session)]
        if facts:
            retained = self._retained(session)
            sampled = sample_facts(facts, session, retained)
            jkey = judgement_key(sampled, self.st.verify_model, self.judge_mode)
            if rec.get("judgement_key") != jkey:
                # the vote inputs moved: drop the stale verdict wholesale rather than keeping
                # two prompt generations in one record, and re-judge the (reused) summary
                for stale in ("coverage", "sampled_ids", "judge_mode", "vote_mode", "coverage_warning"):
                    rec.pop(stale, None)
                missing = empty_strata(facts, retained)
                if missing:
                    log.warning("session %s: no facts in strata %s", session.session_id, ", ".join(missing))
                rec["judgement_key"] = jkey
                rec.update(self._coverage(session, rec["summary"], sampled))
                _write_cache(path, rec)
        self.last_coverage[session.session_id] = rec.get("coverage", {})
        return rec["summary"]

    @staticmethod
    def _retained(session: Session) -> set[str]:
        """Files the compaction re-reads: facts about them survive the boundary in the prompt."""
        ci = session.compact_index()
        ev = session.events[ci] if ci is not None else None
        return set(ev.retained_files) if isinstance(ev, Compact) else set()

    # ---- summary --------------------------------------------------------------------------
    def _summary(self, session: Session, messages_before: list[dict[str, Any]]) -> tuple[str, str]:
        """Ask for the summary, degrading the request shape only if the endpoint refuses it."""
        attempts = [
            ("native", {"tools": TOOLS, "tool_choice": {"type": "none"}}, False),
            ("no_tool_choice", {"tools": TOOLS}, False),
            ("textified", {}, True),
        ]
        if self._summary_mode is not None:  # known-good shape first, the rest still available
            attempts.sort(key=lambda a: a[0] != self._summary_mode)
        last: Exception | str | None = None
        for mode, extra, flatten in attempts:
            msgs = copy.deepcopy(messages_before)  # never mutate the renderer's list
            if flatten:
                msgs = _textify(msgs)
            _append_prompt(msgs)
            budget, text = SUMMARY_TOKENS, None
            for _ in range(2):  # the same shape twice at most: once, then with a bigger budget
                try:
                    resp = self._send(session, msgs, extra, budget)
                except anthropic.BadRequestError as e:
                    last = e
                    break
                stop = getattr(resp, "stop_reason", None)
                if stop == "refusal":  # about the content, so no other shape will help
                    raise RuntimeError(f"session {session.session_id}: summary refused (mode={mode})")
                got = "".join(b.text for b in resp.content if b.type == "text").strip()
                if stop == "max_tokens" and budget < MAX_SUMMARY_TOKENS:
                    # a long conversation simply needs a long summary; buying one bigger answer
                    # is cheaper than degrading the shape and re-sending the whole history
                    budget = min(budget * 2, MAX_SUMMARY_TOKENS)
                    last = f"mode={mode} hit max_tokens; retrying with max_tokens={budget}"
                    log.warning("session %s: %s", session.session_id, last)
                    continue
                if stop == "max_tokens" or not got or SUMMARY_SENTINEL not in got:
                    # truncated even with room, empty, or something other than a summary
                    # (endpoints that ignore `tool_choice: none` answer with tool-call markup)
                    last = f"mode={mode} produced no usable summary (stop={stop}): {got[:120]!r}"
                    log.warning("session %s: %s", session.session_id, last)
                    break
                text = got
                break
            if text is not None:
                self._summary_mode = mode
                return text, mode
        raise RuntimeError(f"session {session.session_id}: no usable summary; last failure: {last}")

    def _send(
        self, session: Session, msgs: list[dict[str, Any]], extra: dict[str, Any], max_tokens: int = SUMMARY_TOKENS
    ) -> Any:
        kw = dict(
            model=self.st.summary_model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=msgs,
            **extra,
        )
        if self._stream:
            try:
                self.calls += 1
                with self.client.messages.stream(**kw) as stream:
                    return stream.get_final_message()
            except anthropic.BadRequestError:
                # could be the request *shape* rather than streaming; only the non-streaming
                # retry of this same request can tell the two apart
                resp = self._create(session, kw)
                self._stream = False
                log.warning("endpoint rejected streaming; continuing without it")
                return resp
            except anthropic.APIStatusError as e:
                raise RuntimeError(f"session {session.session_id}: summary request failed: {e}") from e
        return self._create(session, kw)

    def _create(self, session: Session, kw: dict[str, Any]) -> Any:
        try:
            self.calls += 1
            return self.client.messages.create(**kw)
        except anthropic.BadRequestError:
            raise  # the caller decides whether the shape or streaming was at fault
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"session {session.session_id}: summary request failed: {e}") from e

    # ---- coverage -------------------------------------------------------------------------
    def _coverage(self, session: Session, summary: str, facts: list[dict[str, Any]]) -> dict[str, Any]:
        models = [self.st.summary_model] if self.single_judge else [self.st.summary_model, self.st.verify_model]
        self._vote_modes = []
        votes = [self._vote(m, session, summary, facts) for m in models]
        coverage = _merge_votes(facts, votes)
        rec: dict[str, Any] = {
            "coverage": coverage,
            "sampled_ids": [f["id"] for f in facts],
            "judge_mode": self.judge_mode,
            # the most degraded path any chunk needed: plain > prose > structured
            "vote_mode": next((m for m in ("plain", "prose", "structured") if m in self._vote_modes), "structured"),
        }
        n_covered = sum(1 for v in coverage.values() if v == "covered")
        if facts and n_covered == 0:
            log.warning(
                "session %s: 0 of %d sampled facts judged covered -- the summary may be unusable "
                "or the votes failed (states: %s)",
                session.session_id,
                len(facts),
                {s: sum(1 for v in coverage.values() if v == s) for s in sorted(set(coverage.values()))},
            )
            rec["coverage_warning"] = "no_covered"
        return rec

    def _vote(self, model: str, session: Session, summary: str, facts: list[dict[str, Any]]) -> dict[str, bool]:
        """One voter's opinion. Facts it could not answer for are simply absent (-> unknown)."""
        got: dict[str, bool] = {}
        for chunk in _chunks(facts, VOTE_CHUNK):
            got |= self._judge_chunk(model, session, summary, chunk)
        return got

    def _judge_chunk(
        self, model: str, session: Session, summary: str, chunk: list[dict[str, Any]], depth: int = 0
    ) -> dict[str, bool]:
        qs = "\n".join(f"- id={f['id']} | Q: {f['question']} | expected answer: {f['answer']}" for f in chunk)
        prompt = VERIFY_PROMPT.format(summary=summary, questions=qs)
        try:
            verdicts = self._vote_once(model, session, prompt, {f["id"] for f in chunk})
        except _Truncated:
            if depth >= MAX_SPLIT_DEPTH or len(chunk) < 2:
                log.warning("session %s: voter %s keeps overrunning on %d facts; giving up on them",
                            session.session_id, model, len(chunk))
                return {}
            # too many questions for one answer: halve and ask again
            half = len(chunk) // 2
            out: dict[str, bool] = {}
            for part in (chunk[:half], chunk[half:]):
                out |= self._judge_chunk(model, session, summary, part, depth + 1)
            return out
        if verdicts is None:
            log.warning("session %s: voter %s returned nothing usable for a chunk of %d facts",
                        session.session_id, model, len(chunk))
            return {}
        return verdicts

    def _vote_once(
        self, model: str, session: Session, prompt: str, ids: set[str]
    ) -> dict[str, bool] | None:
        """One vote request (plus at most one degraded retry) for one chunk of facts."""
        if not self._vote_plain:
            try:
                text = self._vote_call(model, session, prompt, structured=True)
            except anthropic.BadRequestError:
                self._vote_plain = True  # outright rejection: the schema will never work here
                text = None
            else:
                answerable = _parse_ids(text)
                if answerable is not None:
                    return {i: i in answerable for i in ids}
                prose = _parse_prose_verdicts(text, ids)
                if prose is not None:
                    # the voter reasoned correctly but skipped the JSON: keep the verdicts it
                    # did state rather than paying for a second, usually worse, answer
                    self._vote_modes.append("prose")
                    return prose
            # accepted `output_config` and then ignored it: retry this chunk in plain mode, but
            # do not latch -- one unstructured reply is not a capability verdict
        text = self._vote_call(model, session, prompt + "\n\n" + VERIFY_JSON_HINT, structured=False)
        answerable = _parse_ids(text)
        if answerable is not None:
            return {i: i in answerable for i in ids}
        prose = _parse_prose_verdicts(text, ids)
        if prose is not None:
            self._vote_modes.append("prose")
        return prose

    def _vote_call(self, model: str, session: Session, prompt: str, structured: bool) -> str | None:
        kw: dict[str, Any] = {
            "model": model,
            "max_tokens": VOTE_TOKENS,
            "messages": [{"role": "user", "content": prompt}],
        }
        output_config: dict[str, Any] = {}
        if structured:
            output_config["format"] = {"type": "json_schema", "schema": VERIFY_SCHEMA}
        if supports_effort(model):
            output_config["effort"] = "low"  # a yes/no vote needs no depth
        if output_config:
            kw["output_config"] = output_config
        try:
            self.calls += 1
            self._vote_modes.append("structured" if structured else "plain")
            resp = self.client.messages.create(**kw)
        except anthropic.BadRequestError:
            raise
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"session {session.session_id}: coverage vote failed: {e}") from e
        stop = getattr(resp, "stop_reason", None)
        if stop == "max_tokens":  # answerable, just not all at once -- the caller splits the chunk
            log.warning("session %s: coverage vote hit max_tokens", session.session_id)
            raise _Truncated
        if stop == "refusal":  # unusable, and emphatically not "nothing is covered"
            log.warning("session %s: coverage vote was refused", session.session_id)
            return None
        return "".join(b.text for b in resp.content if b.type == "text")
