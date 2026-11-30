"""The live agent eval (ev-05): run each case through the real pipeline, score it, report.

    uv run python -m seller_pulse.evals.agent_eval [--case AE-03 ...] [--cases PATH] [--queries PATH]
        [--repeat N] [--delay SECONDS] [--resume REPORT] [--json] [--no-report]

`--cases`/`--queries` point at an alternate case file (e.g. the prompt-tuning holdout set) and
the queries it references; the report records both paths. `--repeat N` runs each case N times:
the report keeps every sample and a case passes by strict majority (use an odd N — a tie fails).

Live, never a pytest test: it needs `GROQ_API_KEY` and the ingested store. The agent runs
through the same `chat.respond` the app uses — no parallel copy of the pipeline. Cases run
sequentially with a `CASE_DELAY_S` pause between them (Groq rate limits; 20 cases is small).

Per case: `respond` (with the case's `fault` injected, ev-07) → `run_checks` +
`check_groundedness` → `judge` → `resolve_dimensions`.
A case passes iff no dimension fails. The score is passed / scored cases against
`PASS_THRESHOLD`; known-gap cases run and are reported but don't count. Dimension and bucket
rates are diagnostic only.

Exit codes mirror `evals/retrieval_eval.py`: 0 at or above the threshold, 1 below, 2 the eval could not
run (no API key, empty store, malformed case file, unknown `--case`, the agent call raised).
A mid-run agent error is exit 2, not a failed case — an outage is not a score.

A Groq 429 is the same: the case is retried after a backoff, and if it is still limited it is
left *unscored* (listed under `rate_limited` in the report, outside the pass rate), never a
FAIL. Two limited cases in a row mean the quota is spent, so the rest of the run is left
unscored too. Any unscored case makes the exit code 2. `--resume REPORT` runs only the cases
that report doesn't hold, and writes one merged report — so a quota-limited baseline can be
finished over several runs.
"""

import asyncio
import json
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from seller_pulse.agent import ToolCallRecord
from seller_pulse.chat import RATE_LIMITED_REPLY, Classifier, respond
from seller_pulse.config import PROJECT_ROOT, Settings, load_settings
from seller_pulse.evals.cases import DEFAULT_AGENT_CASES_PATH, AgentCase, load_cases
from seller_pulse.evals.checks import CheckResult, Dimension, Groundedness, check_groundedness, run_checks
from seller_pulse.evals.faults import inject_fault
from seller_pulse.evals.judge import Attempt, Verdict, judge
from seller_pulse.input_rails import InputRail, build_input_rail
from seller_pulse.llm.base import LLMClient
from seller_pulse.llm import get_client as get_llm_client
from seller_pulse.llm import get_judge_client
from seller_pulse.memory import PreferenceStore
from seller_pulse.prompts import build_system_prompt
from seller_pulse.rag.context import render_context
from seller_pulse.evals.retrieval_eval import DEFAULT_QUERIES_PATH, HarnessError, check_store
from seller_pulse.rag.retrieval import Retriever, build_retriever
from seller_pulse.rag.store import get_client, policy_collection, review_collection
from seller_pulse.router import Route, build_classifier
from seller_pulse.sanitize import sanitize
from seller_pulse.tools import build_memory_tools, build_tools

PASS_THRESHOLD = 0.8
TEMPERATURE = 0
# Pause between cases so a full run stays under Groq's per-minute token limit. `--delay` overrides.
CASE_DELAY_S = 20.0
# A 429 is retried after this pause (Groq's per-minute window), up to RATE_LIMIT_RETRIES times.
RATE_LIMIT_BACKOFF_S = 65.0
RATE_LIMIT_RETRIES = 1
# This many limited cases in a row means the daily quota is gone; stop rather than burn the rest.
MAX_CONSECUTIVE_RATE_LIMITED = 2
REPORTS_DIR = PROJECT_ROOT / "evals" / "reports"
DIMENSIONS = tuple(Dimension)
_MARK = {"pass": "✓", "fail": "✗", "n/a": "–"}


class RateLimited(Exception):
    """No score possible: the agent model answered 429 (no fallback did), or the judge kept erroring."""


@dataclass(frozen=True)
class Pipeline:
    client: LLMClient
    retriever: Retriever
    tools: list[BaseTool]
    classify: Classifier
    judge_model: BaseChatModel
    # Tokens in a string. o200k_base in a real run; injectable so tests needn't fetch the encoding.
    count_tokens: Callable[[str], int]
    seller_id: str = "SELLER-001"
    input_rail: InputRail | None = None  # set by INPUT_RAILS=on


@dataclass(frozen=True)
class CaseRun:
    case: AgentCase
    answer: str
    trace: list[ToolCallRecord]
    routes: frozenset[Route]
    route_fallback: bool
    retrieved_context: str
    checks: list[CheckResult]  # the case's checks, then the automatic groundedness check
    groundedness: Groundedness
    verdict: Verdict
    dimensions: dict[str, str]
    latency_ms: int
    # The routed system prompt only (before RAG context, tool schemas, history) — rt-01's measure.
    system_prompt_tokens: int

    @property
    def passed(self) -> bool:
        return "fail" not in self.dimensions.values()


def _majority(passes: Sequence[bool]) -> bool:
    return sum(passes) * 2 > len(passes)


@dataclass(frozen=True)
class CaseResult:
    """One case's samples (`--repeat`). It passes by strict majority; with one sample it is that sample.

    Dimensions are a per-dimension majority over the samples where they applied — diagnostic,
    like the dimension rates, so they need not agree with `passed`.
    """

    samples: list[CaseRun]

    @property
    def case(self) -> AgentCase:
        return self.samples[0].case

    @property
    def passed(self) -> bool:
        return _majority([s.passed for s in self.samples])

    @property
    def dimensions(self) -> dict[str, str]:
        dims = {}
        for d in DIMENSIONS:
            applied = [s.dimensions[d] for s in self.samples if s.dimensions[d] != "n/a"]
            dims[str(d)] = "n/a" if not applied else "pass" if _majority([r == "pass" for r in applied]) else "fail"
        return dims

    @property
    def latency_ms(self) -> int:
        return round(statistics.median(s.latency_ms for s in self.samples))

    @property
    def system_prompt_tokens(self) -> int:
        return round(statistics.mean(s.system_prompt_tokens for s in self.samples))


@dataclass(frozen=True)
class PriorRun:
    """A case already scored in an earlier report: just what `summarize` reads."""

    case: SimpleNamespace  # scored, bucket
    passed: bool
    dimensions: dict[str, str]
    latency_ms: int
    system_prompt_tokens: int

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "PriorRun":
        return cls(
            case=SimpleNamespace(scored=raw["status"] == "scored", bucket=raw["bucket"]),
            passed=raw["passed"],
            dimensions=raw["dimensions"],
            latency_ms=raw["latency_ms"],
            system_prompt_tokens=raw["system_prompt_tokens"],
        )


def _suspect_key(value: str) -> str:
    """Suspects are bare numbers (`9.6`); tolerate the judge echoing them as `9.6%` or `$9.60`."""
    return value.strip().strip("$%").strip()


def _points_met(verdict: Verdict) -> dict[int, bool]:
    return {p.point: p.met for p in verdict.points}


def resolve_dimensions(
    checks: list[CheckResult], verdict: Verdict, suspects: Sequence[str] = (), must: Sequence[str] = ()
) -> dict[str, str]:
    """Each dimension → fail if anything contributing failed, pass if ≥1 applied, else n/a.

    `tool_use` is deterministic only. For `grounded`, a suspect the judge called `fabricated`,
    or didn't classify at all, is a fail — the judge can't pass its way around one. `behavior`
    is one result per `must` point, on the same rule: a point the judge didn't return is unmet.
    """
    results: dict[str, list[bool]] = {d: [] for d in DIMENSIONS}
    for check in checks:
        results[check.dimension].append(check.passed)
    for dimension in (Dimension.ACCURACY, Dimension.GROUNDED):
        dimension_verdict = getattr(verdict, dimension)
        if dimension_verdict.result != "n/a":
            results[dimension].append(dimension_verdict.result == "pass")
    met = _points_met(verdict)
    results[Dimension.BEHAVIOR] = [met.get(i, False) for i in range(1, len(must) + 1)]
    classified = {_suspect_key(s.value): s.classification for s in verdict.suspects}
    results[Dimension.GROUNDED] += [classified.get(_suspect_key(s)) == "derived" for s in suspects]

    def resolve(passes: list[bool]) -> str:
        if not passes:
            return "n/a"
        return "pass" if all(passes) else "fail"

    return {str(d): resolve(results[d]) for d in DIMENSIONS}


async def run_case(case: AgentCase, pipeline: Pipeline) -> CaseRun:
    tools = inject_fault(pipeline.tools, case.fault) if case.fault else pipeline.tools
    with tempfile.TemporaryDirectory() as memory_root:
        # Memory cases get a throwaway store seeded from the case; every other case runs with no
        # recall, so it can't depend on whatever the seller has really saved.
        store = None
        if case.preferences is not None:
            store = PreferenceStore(Path(memory_root), pipeline.seller_id)
            for key, value in case.preferences:
                store.upsert(key, value)
            tools = [*tools, *build_memory_tools(store)]
        started = time.perf_counter()
        result = await respond(
            case.message,
            list(case.history),
            client=pipeline.client,
            retriever=pipeline.retriever,
            tools=tools,
            classify=pipeline.classify,
            store=store,
            input_rail=pipeline.input_rail,
        )
    latency_ms = round((time.perf_counter() - started) * 1000)
    if result.text == RATE_LIMITED_REPLY:
        raise RateLimited(case.id)
    # The same block `respond` put in the system prompt — retrieval is deterministic for a
    # fixed store. If that ever drifts, expose the context on `ChatResult` instead.
    retrieved_context = render_context(pipeline.retriever.retrieve(sanitize(case.message)))

    checks = run_checks(case.checks, result.text, result.trace)
    grounding = check_groundedness(
        result.text,
        trace=result.trace,
        retrieved_context=retrieved_context,
        query=case.query,
        query_context=case.query_context or "",
        allow=case.groundedness_allow,
    )
    checks.append(grounding.check)
    attempt = Attempt(
        answer=result.text, trace=result.trace, retrieved_context=retrieved_context, suspects=grounding.suspects
    )
    verdict = await judge(pipeline.judge_model, case.rubric, attempt)
    if verdict.judge_error:  # the answer was never judged — unscored, not a FAIL
        raise RateLimited(case.id)
    return CaseRun(
        case=case,
        answer=result.text,
        trace=result.trace,
        routes=result.routes,
        route_fallback=result.route_fallback,
        retrieved_context=retrieved_context,
        checks=checks,
        groundedness=grounding,
        verdict=verdict,
        dimensions=resolve_dimensions(checks, verdict, grounding.suspects, case.must),
        latency_ms=latency_ms,
        system_prompt_tokens=pipeline.count_tokens(build_system_prompt(result.routes)),
    )


# --- summary


def _rate(passed: int, total: int) -> dict[str, Any]:
    return {"passed": passed, "total": total}


def summarize(runs: Sequence[CaseRun | CaseResult | PriorRun]) -> dict[str, Any]:
    scored = [r for r in runs if r.case.scored]
    gaps = [r for r in runs if not r.case.scored]
    passed = sum(r.passed for r in scored)
    dimensions = {}
    for d in DIMENSIONS:
        applicable = [r for r in scored if r.dimensions[d] != "n/a"]
        dimensions[str(d)] = {
            "passed": sum(r.dimensions[d] == "pass" for r in applicable),
            "applicable": len(applicable),
        }
    buckets: dict[str, dict[str, int]] = {}
    for r in scored:
        bucket = buckets.setdefault(r.case.bucket, _rate(0, 0))
        bucket["total"] += 1
        bucket["passed"] += r.passed
    latencies = [r.latency_ms for r in runs]
    prompt_tokens = [r.system_prompt_tokens for r in runs]
    return {
        "score": {
            "passed": passed,
            "scored": len(scored),
            "rate": round(passed / len(scored), 3) if scored else None,
        },
        "known_gap": _rate(sum(r.passed for r in gaps), len(gaps)),
        "dimensions": dimensions,
        "buckets": buckets,
        "latency_ms": {
            "p50": round(statistics.median(latencies)) if latencies else None,
            "max": max(latencies, default=None),
        },
        "system_prompt_tokens": {
            "mean": round(statistics.mean(prompt_tokens)) if prompt_tokens else None,
            "max": max(prompt_tokens, default=None),
        },
    }


def meets_threshold(passed: int, scored: int) -> bool:
    # Exact arithmetic: 12/15 sits exactly on the bar, with no float rounding either side of it.
    return scored == 0 or Fraction(passed, scored) >= Fraction(str(PASS_THRESHOLD))


# --- report


def case_to_json(run: CaseRun) -> dict[str, Any]:
    return {
        "id": run.case.id,
        "source_query": run.case.source_query,
        "bucket": run.case.bucket,
        "status": run.case.status,
        "passed": run.passed,
        "dimensions": run.dimensions,
        "query": run.case.message,
        "must": list(run.case.must),
        "fault": asdict(run.case.fault) if run.case.fault else None,
        "routes": [r.value for r in sorted(run.routes)],
        "route_fallback": run.route_fallback,
        "answer": run.answer,
        "retrieved_context": run.retrieved_context,
        "trace": [asdict(r) for r in run.trace],
        "checks": [asdict(c) for c in run.checks],
        "groundedness": {"ungrounded_ids": run.groundedness.ungrounded_ids, "suspects": run.groundedness.suspects},
        "verdict": run.verdict.model_dump(),
        "latency_ms": run.latency_ms,
        "system_prompt_tokens": run.system_prompt_tokens,
    }


def result_to_json(result: CaseResult) -> dict[str, Any]:
    """One sample keeps the single-run shape; N samples get majority fields plus every sample."""
    if len(result.samples) == 1:
        return case_to_json(result.samples[0])
    case = result.case
    return {
        "id": case.id,
        "source_query": case.source_query,
        "bucket": case.bucket,
        "status": case.status,
        "passed": result.passed,
        "sample_passes": sum(s.passed for s in result.samples),
        "dimensions": result.dimensions,
        "query": case.message,
        "must": list(case.must),
        "fault": asdict(case.fault) if case.fault else None,
        "latency_ms": result.latency_ms,
        "system_prompt_tokens": result.system_prompt_tokens,
        "samples": [case_to_json(s) for s in result.samples],
    }


def _shown(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return ""
    return out.stdout.strip()


def build_report(
    runs: list[CaseResult],
    settings: Settings,
    run_at: datetime,
    prior: Sequence[dict[str, Any]] = (),
    rate_limited: Sequence[str] = (),
    *,
    cases_path: Path = DEFAULT_AGENT_CASES_PATH,
    queries_path: Path = DEFAULT_QUERIES_PATH,
    repeat: int = 1,
) -> dict[str, Any]:
    """`prior` are case dicts carried over from a `--resume` report; `rate_limited` the unscored ids."""
    cases = sorted([*prior, *(result_to_json(r) for r in runs)], key=lambda c: c["id"])
    return {
        "run_at": run_at.isoformat(timespec="seconds"),
        "cases_path": _shown(cases_path),
        "queries_path": _shown(queries_path),
        "repeat": repeat,
        "git_sha": _git("rev-parse", "--short", "HEAD") or "unknown",
        "dirty": bool(_git("status", "--porcelain")),
        "agent_model": settings.agent_model,
        "routing": settings.routing,
        "router_model": settings.router_model if settings.routing else None,
        "judge_model": settings.judge_model,
        "temperature": TEMPERATURE,
        "threshold": PASS_THRESHOLD,
        **summarize([*(PriorRun.from_json(c) for c in prior), *runs]),
        "rate_limited": list(rate_limited),
        "cases": cases,
    }


def write_report(report: dict[str, Any], run_at: datetime, reports_dir: Path | None = None) -> Path:
    reports_dir = reports_dir or REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"{run_at:%Y%m%dT%H%M%S}-{report['git_sha']}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


# --- human log


def render(run: CaseRun) -> None:
    print(f"{run.case.id}  ({run.case.source_query}, {run.case.bucket}, {run.case.status})  "
          f"{'PASS' if run.passed else 'FAIL'}")
    print(f"query: {run.case.query}")
    if fault := run.case.fault:
        print(f"fault: {fault.tool} → {fault.code}" + (f" when {fault.args}" if fault.args else ""))
    print(f"routes: {[r.value for r in sorted(run.routes)]}" + ("  (fallback)" if run.route_fallback else ""))
    print("  " + "  ".join(f"{d} {_MARK[r]}" for d, r in run.dimensions.items()))
    for check in run.checks:
        if not check.passed:
            print(f"  ✗ {check.kind} [{check.dimension}]: {check.detail}")
    if run.verdict.judge_error:
        print(f"  judge error: {run.verdict.accuracy.reasons[0]}")
    for d in (Dimension.ACCURACY, Dimension.GROUNDED):
        if run.dimensions[d] == "fail":
            for missed in getattr(run.verdict, d).missed:
                print(f"  {d} missed: {missed}")
    if run.dimensions[Dimension.BEHAVIOR] == "fail":
        points = {p.point: p for p in run.verdict.points}
        for i, point in enumerate(run.case.must, start=1):
            p = points.get(i)
            if p is None or not p.met:
                print(f"  behavior unmet {i}. {point}" + (f" — {p.evidence}" if p else " — not graded"))
    if run.dimensions[Dimension.GROUNDED] == "fail":
        if run.groundedness.ungrounded_ids:
            print(f"  ungrounded IDs: {run.groundedness.ungrounded_ids}")
        classified = {_suspect_key(s.value): s for s in run.verdict.suspects}
        for suspect in run.groundedness.suspects:
            s = classified.get(_suspect_key(suspect))
            print(f"  suspect {suspect}: " + (f"{s.classification} — {s.basis}" if s else "not classified"))
    print()


def _seconds(ms: int | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.1f}s"


def render_footer(summary: dict[str, Any]) -> None:
    score, gap, latency = summary["score"], summary["known_gap"], summary["latency_ms"]
    rate = "n/a" if score["rate"] is None else f"{score['rate']:.1%}"
    print(f"{score['passed']}/{score['scored']} scored ({rate})  target ≥ {PASS_THRESHOLD:.0%}  "
          f"· known-gap {gap['passed']}/{gap['total']}")
    print(" · ".join(f"{d} {v['passed']}/{v['applicable']}" for d, v in summary["dimensions"].items()))
    buckets = " · ".join(f"{b} {v['passed']}/{v['total']}" for b, v in summary["buckets"].items())
    print(f"{buckets} · latency p50 {_seconds(latency['p50'])} max {_seconds(latency['max'])}")
    tokens = summary["system_prompt_tokens"]
    print(f"system prompt tokens mean {tokens['mean']} max {tokens['max']}")
    print(f"RESULT: {'PASS' if meets_threshold(score['passed'], score['scored']) else 'FAIL'}")


# --- setup + CLI


def build_pipeline(settings: Settings) -> Pipeline:
    chroma = get_client(settings.chroma_path)
    check_store(policy_collection(chroma).count(), review_collection(chroma).count())
    judge_client = get_judge_client(settings, TEMPERATURE)
    return Pipeline(
        client=get_llm_client(settings),  # temperature 0 == TEMPERATURE
        retriever=build_retriever(settings),
        tools=build_tools(settings),
        classify=build_classifier(settings),
        judge_model=judge_client.chat_model,
        count_tokens=_o200k_counter(),
        seller_id=settings.seller_id,
        input_rail=build_input_rail(settings),
    )


def _o200k_counter() -> Callable[[str], int]:
    """gpt-oss's tokenizer. tiktoken is a dev dependency, like the rest of the eval tooling."""
    import tiktoken

    encoding = tiktoken.get_encoding("o200k_base")
    return lambda text: len(encoding.encode(text))


def _case_filter(argv: list[str]) -> list[str]:
    ids = []
    for i, arg in enumerate(argv):
        if arg == "--case":
            if i + 1 >= len(argv):
                raise HarnessError("--case needs a case id")
            ids.append(argv[i + 1])
    return ids


def _delay(argv: list[str]) -> float:
    if "--delay" not in argv:
        return CASE_DELAY_S
    i = argv.index("--delay")
    try:
        delay = float(argv[i + 1])
    except (IndexError, ValueError):
        raise HarnessError("--delay needs a number of seconds") from None
    if delay < 0:
        raise HarnessError("--delay must be ≥ 0")
    return delay


def select_cases(cases: list[AgentCase], ids: list[str]) -> list[AgentCase]:
    if not ids:
        return cases
    unknown = sorted(set(ids) - {c.id for c in cases})
    if unknown:
        raise HarnessError(f"unknown --case id(s): {unknown}")
    return [c for c in cases if c.id in ids]


def _fail(message: str, json_mode: bool) -> int:
    if json_mode:
        print(json.dumps({"error": message}))
    else:
        print(f"ERROR: {message}")
    return 2


async def _run_with_retries(
    case: AgentCase, pipeline: Pipeline, *, json_mode: bool, backoff_s: float, retries: int
) -> CaseRun | None:
    """One sample of `case`, or None if it stayed rate limited through its retries."""
    for attempt in range(retries + 1):
        try:
            return await run_case(case, pipeline)
        except RateLimited:
            if attempt < retries:
                if not json_mode:
                    print(f"{case.id}  rate limited, retrying in {backoff_s:g}s", flush=True)
                await asyncio.sleep(backoff_s)
        except Exception as exc:  # noqa: BLE001 - an agent/Groq error aborts the run (exit 2)
            raise HarnessError(f"{case.id}: agent call failed: {type(exc).__name__}: {exc}") from exc
    return None


async def run_eval(
    cases: list[AgentCase],
    pipeline: Pipeline,
    *,
    json_mode: bool,
    delay_s: float = 0,
    repeat: int = 1,
    backoff_s: float = RATE_LIMIT_BACKOFF_S,
    retries: int = RATE_LIMIT_RETRIES,
) -> tuple[list[CaseResult], list[str]]:
    """Run each case `repeat` times; return the scored results and the ids left unscored.

    A case with any sample still rate limited after its retries is unscored as a whole.
    """
    results: list[CaseResult] = []
    limited: list[str] = []
    streak = 0
    started = False
    for case in cases:
        if streak >= MAX_CONSECUTIVE_RATE_LIMITED:
            limited.append(case.id)  # quota is spent; don't burn time on the rest
            continue
        samples: list[CaseRun] = []
        for n in range(1, repeat + 1):
            if started and delay_s:
                # Outside run_case, so the pause never lands in a case's latency_ms.
                await asyncio.sleep(delay_s)
            started = True
            run = await _run_with_retries(case, pipeline, json_mode=json_mode, backoff_s=backoff_s, retries=retries)
            if run is None:
                break
            if json_mode:
                line = case_to_json(run) | ({"sample": n} if repeat > 1 else {})
                print(json.dumps(line, ensure_ascii=False), flush=True)
            else:
                if repeat > 1:
                    print(f"[sample {n}/{repeat}]")
                render(run)
            samples.append(run)
        if len(samples) < repeat:
            streak += 1
            limited.append(case.id)
            if not json_mode:
                print(f"{case.id}  UNSCORED (rate limited)\n")
            continue
        streak = 0
        result = CaseResult(samples)
        if repeat > 1 and not json_mode:
            passes = sum(s.passed for s in samples)
            print(f"{case.id}  majority {'PASS' if result.passed else 'FAIL'} ({passes}/{repeat})\n")
        results.append(result)
    return results, limited


def _path_arg(argv: list[str], flag: str) -> Path | None:
    if flag not in argv:
        return None
    i = argv.index(flag)
    if i + 1 >= len(argv):
        raise HarnessError(f"{flag} needs a path")
    return Path(argv[i + 1])


def _repeat(argv: list[str]) -> int:
    if "--repeat" not in argv:
        return 1
    i = argv.index("--repeat")
    try:
        repeat = int(argv[i + 1])
    except (IndexError, ValueError):
        raise HarnessError("--repeat needs a whole number") from None
    if repeat < 1:
        raise HarnessError("--repeat must be ≥ 1")
    return repeat


def load_prior(path: Path, cases_path: Path) -> list[dict[str, Any]]:
    """The scored cases of an earlier report. Its `rate_limited` ones aren't in `cases`, so they re-run.

    The report must come from the same case file — merging original and holdout cases would
    silently corrupt both. Reports older than `--cases` ran the default file.
    """
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        prior = report["cases"]
    except (OSError, ValueError, KeyError) as exc:
        raise HarnessError(f"cannot resume from {path}: {exc}") from exc
    recorded = report.get("cases_path", _shown(DEFAULT_AGENT_CASES_PATH))
    if recorded != _shown(cases_path):
        raise HarnessError(f"cannot resume from {path}: it ran {recorded}, not {_shown(cases_path)}")
    return prior


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    json_mode = "--json" in argv

    try:
        settings = load_settings()
        if not settings.llm_api_key:
            raise HarnessError(f"{settings.api_key_name} is not set — the agent eval calls the LLM live")
        cases_path = _path_arg(argv, "--cases") or DEFAULT_AGENT_CASES_PATH
        queries_path = _path_arg(argv, "--queries") or DEFAULT_QUERIES_PATH
        for path in (cases_path, queries_path):
            if not path.is_file():
                raise HarnessError(f"no such file: {path}")
        cases = select_cases(load_cases(cases_path, queries_path), _case_filter(argv))
        resume = _path_arg(argv, "--resume")
        prior = load_prior(resume, cases_path) if resume else []
        done = {c["id"] for c in prior}
        cases = [c for c in cases if c.id not in done]
        delay_s = _delay(argv)
        repeat = _repeat(argv)
        pipeline = build_pipeline(settings)
    except Exception as exc:  # noqa: BLE001 - this boundary converts any setup failure to exit 2
        return _fail(f"could not run agent eval: {exc}", json_mode)

    run_at = datetime.now()
    if not json_mode:
        print("SellerPulse agent eval")
        router = settings.router_model if settings.routing else "off"
        print(f"agent: {settings.agent_model}   router: {router}   "
              f"judge: {settings.judge_model}   temperature: {TEMPERATURE}")
        resumed = f"   resumed: {len(prior)} done" if prior else ""
        repeated = f" ×{repeat}" if repeat > 1 else ""
        print(f"cases: {len(cases)}{repeated} from {_shown(cases_path)}   delay: {delay_s:g}s   "
              f"run: {run_at.isoformat(timespec='seconds')}{resumed}")
        print()
        print("─" * 66)

    try:
        runs, rate_limited = asyncio.run(
            run_eval(cases, pipeline, json_mode=json_mode, delay_s=delay_s, repeat=repeat)
        )
    except HarnessError as exc:
        return _fail(f"agent eval aborted: {exc}", json_mode)

    summary = summarize([*(PriorRun.from_json(c) for c in prior), *runs])
    if not json_mode:
        print("─" * 66)
        render_footer(summary)
    if "--no-report" not in argv:
        report = build_report(
            runs, settings, run_at, prior, rate_limited,
            cases_path=cases_path, queries_path=queries_path, repeat=repeat,
        )
        shown = _shown(write_report(report, run_at))
        if not json_mode:
            print(f"report: {shown}")
            if rate_limited:
                print(f"resume the rest with: --resume {shown}")
    if rate_limited:
        # Unscored cases are an incomplete run, not a pass or a fail.
        return _fail(f"{len(rate_limited)} case(s) unscored (rate limited): {', '.join(rate_limited)}", json_mode)

    return 0 if meets_threshold(summary["score"]["passed"], summary["score"]["scored"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
