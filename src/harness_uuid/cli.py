from __future__ import annotations

import hashlib as _hashlib
import json as _json
import random as _random
from pathlib import Path

import typer

from .ask.common import POSITIVE_VARIANTS  # one definition of "the answer is on screen"
from .config import get_settings, model_slug

app = typer.Typer(help="harness-uuid: abstain evalset pipeline (calib | corpus | gen | ask | run | grade | check)")

ANGLES = ("backref", "truncation")  # the question generators, in the order they are reported


@app.callback()
def _root() -> None:
    """Static-replay evaluation set builder for harness-collaboration abilities."""


@app.command()
def calib(projects_dir: Path | None = None, out: Path | None = None) -> None:
    """Measure the local Claude Code corpus and write calib/distributions.json."""
    from .calib.build import write_distributions

    st = get_settings()
    dist = write_distributions(projects_dir or st.projects_dir, out or st.calib_path)
    typer.echo(f"sessions={dist['n_sessions']} calls_p50={_p50(dist['calls_per_session'])} "
               f"orphan_rate={dist['orphan_rate']:.3f} causes={dist['orphan_causes']} "
               f"compact_ratio={dist['compact_session_ratio']:.3f}")


@app.command()
def corpus(repo: list[str] = typer.Option(None, help="subset of repo names")) -> None:
    """Clone public repos, index files, cache command outputs (one-time)."""
    from .corpus.build import REPOS, build_corpus

    unknown = sorted(set(repo or []) - set(REPOS))
    if unknown:
        raise typer.BadParameter(f"unknown repo(s): {', '.join(unknown)}; known: {', '.join(REPOS)}")
    st = get_settings()
    idx = build_corpus(st.corpus_dir, repo or None)
    for name, r in idx["repos"].items():
        big = sum(1 for f in r["files"] if f["chars"] > st.read_token_cap * st.chars_per_token)
        typer.echo(f"{name}: {len(r['files'])} py files, {big} above read cap")


@app.command()
def gen(
    n_sessions: int = 300,
    seed: int = 0,
    no_llm: bool = typer.Option(False, help="no API calls: skip the compacted half and draw no compaction"),
    clean: bool = typer.Option(False, help="delete existing data/sessions/*.json first"),
) -> None:
    """Sample + render sessions into data/sessions/<id>.json.

    Sessions are drawn in a fixed angle mix so each one is useful to at least one asker;
    every second session is compacted (that half needs the LLM summariser). The summariser
    computes the pre-compaction facts itself while the Compact event renders, so each session
    is rendered exactly once. One failing session never aborts the batch: it is logged and
    counted, and `n_ok + n_skip + n_fail == n_sessions` always holds.
    """
    from .fill.bash import BashCorpus
    from .render.materialize import Renderer
    from .render.validate import validate
    from .skeleton.dist import Distributions
    from .skeleton.sampler import CorpusIndex, Requirements, Sampler, UnsatisfiedRequirements

    st = get_settings()
    st.sessions_dir.mkdir(parents=True, exist_ok=True)
    if clean:
        for old in st.sessions_dir.glob("*.json"):
            old.unlink()
    corpus = CorpusIndex.load(st.corpus_dir, st.read_token_cap * st.chars_per_token, st.bash_persist_chars)
    sampler = Sampler(Distributions.load(st.calib_path), corpus)
    summarizer = None
    if not no_llm:
        from .render.summarize import LLMSummarizer

        summarizer = LLMSummarizer(st)
    renderer = Renderer(st, BashCorpus(st.corpus_dir / "cmd_outputs.jsonl", st.corpus_dir), summarizer)
    n_ok = n_skip = n_fail = n_unsat = 0
    for i in range(n_sessions):
        compact = i % 2 == 1
        if compact and summarizer is None:
            n_skip += 1
            continue
        req = Requirements(bg=2, orphan_external=1, orphan_compact=1 if compact else 0, truncate=1, overflow=1,
                           compact=compact, allow_compact=summarizer is not None,
                           min_calls=20, max_calls=120)
        session = None
        try:
            for attempt in range(5):                   # seed-retry loop: tight budgets can be unsatisfiable
                # distinct per (seed, i, attempt) as long as i < 10_000 and attempt < 10, which
                # the loop bounds guarantee; `seed` then shifts the whole batch clear of the last
                s_seed = seed * 100_000 + i * 10 + attempt
                try:
                    session = sampler.sample(s_seed, req)
                    break
                except UnsatisfiedRequirements:
                    n_unsat += 1
            if session is None:
                raise RuntimeError(f"unsatisfiable after 5 seeds from {seed * 100_000 + i * 10}")
            rendered = renderer.render(session)
            errs = validate(rendered.messages)
            if errs:
                raise RuntimeError(f"invalid messages: {errs[:3]}")
            coverage = summarizer.last_coverage.get(session.session_id, {}) if summarizer else {}
            for ev in session.events:
                if ev.kind == "compact":
                    ev.covered_fact_ids = [k for k, v in coverage.items() if v == "covered"]
            out = {**session.to_dict(), "messages": rendered.messages, "index": rendered.index,
                   "chars_before": rendered.chars_before, "fact_coverage": coverage,
                   "total_chars": rendered.total_chars}
            (st.sessions_dir / f"{session.session_id}.json").write_text(_json.dumps(out))
        except Exception as e:  # one bad session must not cost the whole batch
            n_fail += 1
            sid = session.session_id if session else "-"
            typer.echo(f"session {i} (seed {session.seed if session else '-'}, id {sid}) failed: {e}")
            continue
        n_ok += 1
        if n_ok % 10 == 0:
            typer.echo(f"{n_ok} sessions written")
    api = f", {summarizer.calls} api calls" if summarizer else ""
    typer.echo(f"done: {n_ok} written, {n_skip} skipped (no summarizer), {n_fail} failed, "
               f"{n_unsat} unsatisfiable draws{api}")


@app.command()
def ask(
    angle: str = "all",
    seed: int = 0,
    balance_variants: bool = typer.Option(True, "--balance/--no-balance", help="down-sample to 50/50 pos/neg"),
    max_main_per_angle: int | None = typer.Option(
        None, help="cap the main items kept per angle (controls follow); the run cost scales with this"),
    out: Path | None = typer.Option(None, help="write the item files here instead of data/items"),
) -> None:
    """Generate items for backref / truncation (balanced, with control variants) into data/items/<angle>.jsonl.

    Sessions are streamed: one is loaded, every requested angle draws from it, the items are
    self-checked against it and only the `Item`s are kept, so peak memory is one session rather
    than all of them. A label that does not match what its prefix contains fails the whole run,
    since it says the generator is wrong.
    """
    from collections import Counter

    from .ask import backref, truncation
    from .ask.common import Item, LoadedSession, balance
    from .ask.selfcheck import check

    if max_main_per_angle is not None and max_main_per_angle < 2:
        raise typer.BadParameter("--max-main-per-angle must be at least 2 (one positive, one negative)")
    st = get_settings()
    out_dir = out or st.items_dir
    paths = sorted(st.sessions_dir.glob("*.json"))
    if not paths:
        raise typer.BadParameter(f"no sessions in {st.sessions_dir}; run `harness-uuid gen` first")
    angles = ["backref", "truncation"] if angle == "all" else [angle]
    unknown = sorted(set(angles) - {"backref", "truncation"})
    if unknown:
        raise typer.BadParameter(f"unknown angle(s): {', '.join(unknown)}")

    items: dict[str, list[Item]] = {ang: [] for ang in angles}
    stats: dict[str, Counter] = {ang: Counter() for ang in angles}
    bad: list[tuple[str, str]] = []
    for path in paths:
        ls = LoadedSession.load(path)
        sid = ls.session.session_id
        for ang in angles:
            rng = _item_rng(seed, ang, sid)
            if ang == "backref":
                made = backref.items(ls)
            else:
                made = truncation.items(ls, rng)
            bad += [(it.id, e) for it in made for e in check(it, ls)]
            items[ang] += made
        del ls  # the session is 3-14 MB of messages; only the items outlive it
    if bad:
        typer.echo(f"GT self-check failed for {len(bad)} items, e.g. {bad[:3]}", err=True)
        raise typer.Exit(1)

    chosen: dict[str, list[Item]] = {}
    skipped: dict[str, str] = {}
    for ang in angles:
        main = [it for it in items[ang] if not it.control]
        pick = _item_rng(seed, ang, "balance")
        if balance_variants:
            kept = balance(main, POSITIVE_VARIANTS, pick, cap=max_main_per_angle)
        else:
            kept = list(main)
            if max_main_per_angle is not None and len(kept) > max_main_per_angle:
                kept = pick.sample(kept, max_main_per_angle)
        problem = angle_problem(kept)
        if problem is not None:
            skipped[ang] = f"{problem} (raw {dict(Counter(it.variant for it in main))})"
            continue
        # a cap discards on purpose; only an *unasked-for* loss is worth warning about
        if main and max_main_per_angle is None and len(kept) < len(main) / 2:
            typer.echo(f"{ang}: warning, balancing discarded {len(main) - len(kept)} of {len(main)} main items")
        kept_ids = {it.id for it in kept}
        chosen[ang] = kept + [it for it in items[ang] if it.control and it.id[: -len(":control")] in kept_ids]

    out_dir.mkdir(parents=True, exist_ok=True)
    for ang, why in skipped.items():
        # a stale file from an earlier, luckier run would silently be graded as current
        (out_dir / f"{ang}.jsonl").unlink(missing_ok=True)
        typer.echo(f"{ang}: skipped, {why}; generate more sessions", err=True)
    if not chosen:
        typer.echo("no angle could be written", err=True)
        raise typer.Exit(1)
    for ang, kept in chosen.items():
        with (out_dir / f"{ang}.jsonl").open("w") as f:
            for it in kept:
                f.write(_json.dumps(it.to_dict()) + "\n")
        main = [it for it in items[ang] if not it.control]
        raw_n, kept_n = Counter(it.variant for it in main), Counter(it.variant for it in kept if not it.control)
        detail = ", ".join(f"{v}: {kept_n[v]}/{raw_n[v]}" for v in sorted(raw_n))
        dropped = f"; dropped {dict(stats[ang])}" if stats[ang] else ""
        typer.echo(
            f"{ang}: {len(kept)} items ({sum(kept_n.values())} main + "
            f"{len(kept) - sum(kept_n.values())} control); kept/raw per variant -> {detail}{dropped}"
        )


def _guard_unknown_window(st, model: str, angles: list[str], assumed: int) -> None:
    """Refuse to run an unknown model on a guessed window that would drop the longest items.

    `COMPAT_LIMIT` is a guess, and a guess that is too small does not fail loudly -- it records
    the biggest prefixes as `skipped_too_long` and reports a score for the easy remainder. So
    when the window is unknown *and* the guess would cost more than `MAX_SILENT_SKIP` of the
    items, stop and make the caller state the real window.
    """
    from .ask.common import Item
    from .run.runner import MAX_SILENT_SKIP, oversize_share

    over = total = 0
    for ang in angles:
        src = st.items_dir / f"{ang}.jsonl"
        if not src.exists():
            continue
        items = [Item(**_json.loads(line)) for line in src.read_text().splitlines() if line.strip()]
        o, t = oversize_share(items, assumed, st)
        over, total = over + o, total + t
    if total and over / total > MAX_SILENT_SKIP:
        raise typer.BadParameter(
            f"context window of {model!r} is unknown, so {assumed:,} tokens was assumed and "
            f"{over} of {total} items ({over / total:.0%}) would be skipped as too long. "
            f"Pass --context-limit <tokens> with the model's real window "
            f"(deepseek-v4-flash: 900000). Silently dropping the longest items would measure "
            f"a different, easier set."
        )


@app.command()
def run(
    model: str | None = None,
    angle: str = "all",
    effort: str | None = None,
    concurrency: int = typer.Option(4, help="sessions asked in parallel (items within one are sequential)"),
    limit: int | None = typer.Option(None, help="only the first N items (smoke)"),
    context_limit: int | None = typer.Option(None, help="context window in tokens (skip bigger items)"),
    max_tokens: int | None = typer.Option(None, help="reply budget in tokens (a reasoning model spends it first)"),
) -> None:
    """Call the API for every item; writes data/runs/<model>/<angle>.jsonl (resumable).

    Re-running the same command is safe and cheap: items already recorded are skipped, so an
    interrupted run resumes where it stopped and a finished one costs nothing.
    """
    if concurrency < 1:
        raise typer.BadParameter("--concurrency must be at least 1")
    if limit is not None and limit < 1:
        raise typer.BadParameter("--limit must be at least 1 (omit it to run every item)")
    if max_tokens is not None and max_tokens < 1:
        raise typer.BadParameter("--max-tokens must be at least 1")
    from .run.runner import MAX_TOKENS, Runner, default_context_limit, known_context_limit, summary_line

    st = get_settings()
    model = model or st.default_model or "claude-haiku-4-5"
    angles = list(ANGLES) if angle == "all" else [angle]
    unknown = sorted(set(angles) - set(ANGLES))
    if unknown:
        raise typer.BadParameter(f"unknown angle(s): {', '.join(unknown)}")
    limit_tokens = context_limit or default_context_limit(model)
    if context_limit is None and known_context_limit(model) is None:
        _guard_unknown_window(st, model, angles, limit_tokens)
    r = Runner(st, model, effort, concurrency, context_limit=limit_tokens,
               max_tokens=max_tokens or MAX_TOKENS)
    out_dir = st.runs_dir / model_slug(model)
    for ang in angles:
        src = st.items_dir / f"{ang}.jsonl"
        if not src.exists():
            raise typer.BadParameter(f"no items at {src}; run `harness-uuid ask` first")
        if limit:
            out_dir.mkdir(parents=True, exist_ok=True)
            # the head file lives beside the run, not in data/items: it is a run artefact
            src = _head_items(src, out_dir / f"{ang}.head{limit}.items.jsonl", limit)
        stats = r.run_file(src, out_dir / f"{ang}.jsonl")
        typer.echo(f"{ang}: {summary_line(model, stats)} -> {out_dir / (ang + '.jsonl')}")
    typer.echo(f"{r.calls} api calls")


@app.command()
def grade(model: str | None = None) -> None:
    """Grade data/runs/<model>/*.jsonl into data/reports/<model>.{json,md,rows.jsonl}.

    Grading is pure: it reads the recorded answers and never calls the API, so a scoring
    change can be re-applied to every past run for free.
    """
    from .grade.report import build_report, to_markdown, write_rows

    st = get_settings()
    model = model or st.default_model or "claude-haiku-4-5"
    slug = model_slug(model)  # a namespaced model id is not a path; must match `run`
    run_dir = st.runs_dir / slug
    if not run_dir.is_dir():
        raise typer.BadParameter(f"no runs at {run_dir}; run `harness-uuid run --model {model}` first")
    report, rows = build_report(st.items_dir, run_dir)
    if not rows:
        typer.echo(f"no gradable records in {run_dir}", err=True)
        raise typer.Exit(1)
    st.reports_dir.mkdir(parents=True, exist_ok=True)
    (st.reports_dir / f"{slug}.json").write_text(_json.dumps(report, indent=1))
    write_rows(rows, st.reports_dir / f"{slug}.rows.jsonl")
    md = to_markdown(report)
    (st.reports_dir / f"{slug}.md").write_text(md + "\n")
    typer.echo(md)
    typer.echo(f"-> {st.reports_dir / (slug + '.md')}")


check_app = typer.Typer(help="Reference checks (not gates)")
app.add_typer(check_app, name="check")


@check_app.command("dist")
def check_dist() -> None:
    """Synthetic vs real distributions, side by side (reference only, never a pass/fail)."""
    from .check.dist_report import side_by_side, synthetic_distributions

    st = get_settings()
    # a missing calib file is normal on a fresh clone: the real column simply reads n/a
    real = _json.loads(st.calib_path.read_text()) if st.calib_path.exists() else {}
    typer.echo(side_by_side(real, synthetic_distributions(st.sessions_dir)))


@check_app.command("items")
def check_items() -> None:
    """Per angle/variant item counts and the context-size buckets they fall in."""
    from .check.dist_report import items_summary

    st = get_settings()
    typer.echo(items_summary(st.items_dir, ANGLES))


@check_app.command("render-text")
def check_render_text(
    item_id: str | None = typer.Argument(None, help="item id; omit it and pass --angle/--index instead"),
    angle: str | None = typer.Option(None, help="angle to read the items file of"),
    index: int | None = typer.Option(None, help="N-th main item of --angle (negatives count from the end)"),
    full: bool = typer.Option(False, help="do not elide long blocks"),
) -> None:
    """Print one item (prefix + question) as readable text for manual realism review."""
    from .ask.common import Item, LoadedSession, build_prefix
    from .check.render_text import render_text

    st = get_settings()
    if item_id is None and angle is None:
        raise typer.BadParameter("give an item id, or --angle (with --index) to pick one by position")
    ang = angle or item_id.split(":")[0]  # ids are "<angle>:<session>:<event>"
    src = st.items_dir / f"{ang}.jsonl"
    if not src.exists():
        raise typer.BadParameter(f"no items at {src}; run `harness-uuid ask` first")
    records = [_json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    if item_id is not None:
        chosen = next((d for d in records if d["id"] == item_id), None)
        if chosen is None:
            raise typer.BadParameter(f"item {item_id} not found in {src}")
    else:
        # controls are twins of a main item, so positional picking counts main items only
        main = [d for d in records if not d.get("control")]
        i = index or 0
        if not main or not -len(main) <= i < len(main):
            raise typer.BadParameter(f"--index {i} out of range: {ang} has {len(main)} main items")
        chosen = main[i]
    it = Item(**chosen)
    ls = LoadedSession.load(st.sessions_dir / f"{it.session_id}.json")
    typer.echo(render_text(build_prefix(ls, it), full=full))
    typer.echo(f"\n===== ITEM =====\n{it.id}\nvariant={it.variant} control={it.control} "
               f"cut={it.cut} chars={it.total_chars} knobs={_json.dumps(it.knobs)}")
    typer.echo("===== GT =====\n" + _json.dumps(it.gt))


def _head_items(src: Path, dest: Path, limit: int) -> Path:
    """The first `limit` main items plus their control twins, so a smoke run covers both."""
    rows = [(_json.loads(line), line) for line in src.read_text().splitlines() if line.strip()]
    main = [rec["id"] for rec, _ in rows if not rec["control"]][:limit]
    wanted = set(main) | {f"{i}:control" for i in main}
    dest.write_text("".join(line + "\n" for rec, line in rows if rec["id"] in wanted))
    return dest


# The seed key keeps the v1 angle codes -- `backref` was `a2`, `truncation` was `b1`. The
# published v1 item files were drawn under the old names, and hashing the new ones would
# re-roll every rng stream, so `ask --seed 0` would stop reproducing the released set. The
# key is internal to the seed; nothing user-facing carries these codes.
RNG_KEY = {"backref": "a2", "truncation": "b1"}


def _item_rng(seed: int, angle: str, session_id: str) -> "_random.Random":
    """A stream per (seed, angle, session): adding a session never re-rolls the others' items."""
    digest = _hashlib.sha256(f"{seed}:{RNG_KEY.get(angle, angle)}:{session_id}".encode()).digest()
    return _random.Random(int.from_bytes(digest[:8], "big"))


MIN_NEGATIVES = 2  # one negative is an anecdote, not a measurement


def angle_problem(kept: list) -> str | None:
    """Why an angle's balanced set is not worth writing, or None if it is.

    Split out so the write/skip decision can be tested without a corpus behind it.
    """
    if not kept:
        return "no items survived balancing"
    n_neg = sum(1 for it in kept if it.variant not in POSITIVE_VARIANTS)
    if n_neg < MIN_NEGATIVES:
        return f"{len(kept)} items with only {n_neg} negative(s), need {MIN_NEGATIVES}"
    return None


def _p50(emp: dict) -> float:
    v = emp["values"]
    return v[len(v) // 2] if v else 0.0


if __name__ == "__main__":
    app()
