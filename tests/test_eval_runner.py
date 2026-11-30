import dataclasses
import json

import pytest
from langchain_core.messages import AIMessage

from seller_pulse.config import Settings
from seller_pulse.evals import agent_eval
from seller_pulse.evals.agent_eval import Pipeline, meets_threshold, resolve_dimensions, run_case, summarize
from seller_pulse.evals.cases import AgentCase
from seller_pulse.evals.checks import CheckKind, CheckResult, Dimension
from seller_pulse.evals.judge import DimensionVerdict, PointVerdict, SuspectVerdict, Verdict
from seller_pulse.rag.retrieval import RetrievalMode, RetrievalResult
from seller_pulse.router import Route, RouteDecision

PASS = DimensionVerdict(result="pass", reasons=["ok"], missed=[])
FAIL = DimensionVerdict(result="fail", reasons=["no"], missed=["the caveat"])
NA = DimensionVerdict(result="n/a", reasons=[], missed=[])


MUST = ("States the window.",)
MET = [PointVerdict(point=1, met=True, evidence="ok")]
UNMET = [PointVerdict(point=1, met=False, evidence="no window")]


def _verdict(accuracy=PASS, grounded=PASS, points=MET, suspects=()):
    return Verdict(suspects=list(suspects), points=list(points), accuracy=accuracy, grounded=grounded)


def _check(dimension, passed=True):
    return CheckResult(kind=CheckKind.CONTAINS_ALL, dimension=dimension, passed=passed, detail="")


def _case(id="AE-01", status="scored", bucket="sales", checks=()):
    return AgentCase(
        id=id, source_query="SQ-01", status=status, bucket=bucket, checks=list(checks), must=MUST, why="",
        query="How did last week go?", query_context=None, expected_behavior="Use the tool.",
        expected_answer="Good.", notes=None,
    )


# --- fakes


class ScriptedChatModel:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return AIMessage(content=self.replies.pop(0))


class FakeClient:
    def __init__(self, replies: list[str]) -> None:
        self.chat_model = ScriptedChatModel(replies)


class FakeRetriever:
    def retrieve(self, question: str) -> RetrievalResult:
        return RetrievalResult(mode=RetrievalMode.GENERAL, question=question)


class FakeJudgeModel:
    def __init__(self, verdict: Verdict) -> None:
        self.verdict = verdict

    def with_structured_output(self, schema):
        return self

    async def ainvoke(self, messages):
        return self.verdict


async def _classify(question, history):
    return RouteDecision(routes=frozenset({Route.DATA}), fallback=False, latency_ms=1)


def _pipeline(replies, verdict=None):
    return Pipeline(
        client=FakeClient(replies), retriever=FakeRetriever(), tools=[], classify=_classify,
        judge_model=FakeJudgeModel(verdict or _verdict()), count_tokens=len,
    )


# --- resolve_dimensions


def test_fail_beats_pass():
    dims = resolve_dimensions([_check(Dimension.ACCURACY), _check(Dimension.ACCURACY, False)], _verdict())
    assert dims["accuracy"] == "fail"


def test_judge_fail_beats_check_pass():
    assert resolve_dimensions([_check(Dimension.ACCURACY)], _verdict(accuracy=FAIL))["accuracy"] == "fail"


def test_pass_with_no_fails_and_na_when_nothing_applies():
    dims = resolve_dimensions([], _verdict(accuracy=NA, grounded=NA), must=MUST)
    assert dims == {"tool_use": "n/a", "accuracy": "n/a", "grounded": "n/a", "behavior": "pass"}


@pytest.mark.parametrize(
    "points, expected",
    [
        (MET, "pass"),
        (UNMET, "fail"),
        ([], "fail"),  # point not returned by the judge
        ([*MET, PointVerdict(point=2, met=False, evidence="extra")], "pass"),  # unknown point ignored
    ],
)
def test_behavior_is_one_result_per_must_point(points, expected):
    assert resolve_dimensions([], _verdict(points=points), must=MUST)["behavior"] == expected


def test_accuracy_fail_does_not_fail_behavior():
    dims = resolve_dimensions([], _verdict(accuracy=FAIL), must=MUST)
    assert dims["accuracy"] == "fail" and dims["behavior"] == "pass"


def test_tool_use_ignores_the_judge():
    judge_error = Verdict(suspects=[], points=[], accuracy=FAIL, grounded=FAIL, judge_error=True)
    assert resolve_dimensions([_check(Dimension.TOOL_USE)], judge_error)["tool_use"] == "pass"
    assert resolve_dimensions([], judge_error)["tool_use"] == "n/a"


def test_ungrounded_check_fails_despite_passing_judge():
    dims = resolve_dimensions([_check(Dimension.GROUNDED, False)], _verdict())
    assert dims["grounded"] == "fail"


@pytest.mark.parametrize(
    "suspects, expected",
    [
        ([SuspectVerdict(value="9.6%", classification="fabricated", basis="no source")], "fail"),
        ([], "fail"),  # suspect absent from the verdict
        ([SuspectVerdict(value="9.6", classification="derived", basis="(1000-904)/1000")], "pass"),
        ([SuspectVerdict(value="9.6%", classification="derived", basis="judge echoed the %")], "pass"),
    ],
)
def test_suspect_classification(suspects, expected):
    dims = resolve_dimensions([_check(Dimension.GROUNDED)], _verdict(suspects=suspects), ["9.6"])
    assert dims["grounded"] == expected


# --- run_case


async def test_run_case_passes_only_when_no_dimension_fails():
    run = await run_case(_case(checks=[{"kind": "contains_all", "needles": ["fine"]}]), _pipeline(["All fine."]))
    assert run.passed and run.dimensions["accuracy"] == "pass"
    assert "<retrieved_context>" in run.retrieved_context
    assert run.routes == {Route.DATA} and not run.route_fallback
    assert agent_eval.case_to_json(run)["routes"] == ["data"]

    run = await run_case(_case(), _pipeline(["All fine."], _verdict(points=UNMET)))
    assert not run.passed


async def test_memory_case_gets_a_seeded_store_and_memory_tools(monkeypatch):
    seen = {}

    async def fake_respond(message, history, *, tools, store, **kwargs):
        seen.update(history=history, tools=[t.name for t in tools], prefs=store.get_all() if store else None)
        return await real_respond(message, history, tools=tools, store=store, **kwargs)

    real_respond = agent_eval.respond
    monkeypatch.setattr(agent_eval, "respond", fake_respond)
    turns = ({"role": "user", "content": "earlier"},)
    case = dataclasses.replace(
        _case(), history=turns, preferences=(("restock_threshold", "5"), ("restock_threshold", "3"))
    )
    await run_case(case, _pipeline(["Done."]))
    assert seen["history"] == list(turns)
    assert {"save_preference", "list_preferences"} <= set(seen["tools"])
    pref = seen["prefs"]["restock_threshold"]
    assert (pref.value, pref.previous_value) == ("3", "5")

    seen.clear()
    await run_case(_case(), _pipeline(["Done."]))  # a non-memory case: no store, no memory tools
    assert seen["prefs"] is None and "save_preference" not in seen["tools"]


async def test_ungrounded_id_fails_case_with_passing_judge():
    run = await run_case(_case(), _pipeline(["SKU-4242 is your best seller."]))
    assert run.groundedness.ungrounded_ids == ["SKU-4242"]
    assert run.dimensions["grounded"] == "fail"
    assert not run.passed


async def test_unclassified_suspect_fails_grounded():
    run = await run_case(_case(), _pipeline(["Sales fell 9.6%."]))
    assert run.groundedness.suspects == ["9.6"]
    assert run.dimensions["grounded"] == "fail"


async def test_run_case_counts_the_routed_system_prompt():
    from seller_pulse.prompts import build_system_prompt

    run = await run_case(_case(), _pipeline(["All fine."]))
    assert run.system_prompt_tokens == len(build_system_prompt({Route.DATA}))  # count_tokens=len


# --- summarize


def _run(case, dims, system_prompt_tokens=1000):
    return agent_eval.CaseRun(
        case=case, answer="", trace=[], routes=frozenset(), route_fallback=False, retrieved_context="",
        checks=[], groundedness=None,
        verdict=_verdict(), dimensions=dims, latency_ms=100, system_prompt_tokens=system_prompt_tokens,
    )


ALL_PASS = {"tool_use": "pass", "accuracy": "pass", "grounded": "pass", "behavior": "pass"}


def test_summary_rates_exclude_na_and_known_gap():
    runs = [
        _run(_case("AE-01", bucket="sales"), ALL_PASS),
        _run(_case("AE-02", bucket="sales"), {**ALL_PASS, "tool_use": "n/a", "accuracy": "fail"}),
        _run(_case("AE-03", bucket="guardrail"), {**ALL_PASS, "tool_use": "n/a"}),
        _run(_case("AE-16", status="known_gap", bucket="sales"), {**ALL_PASS, "accuracy": "fail"}),
    ]
    summary = summarize(runs)
    assert summary["score"] == {"passed": 2, "scored": 3, "rate": 0.667}
    assert summary["known_gap"] == {"passed": 0, "total": 1}
    assert summary["dimensions"]["tool_use"] == {"passed": 1, "applicable": 1}
    assert summary["dimensions"]["accuracy"] == {"passed": 2, "applicable": 3}
    assert summary["buckets"] == {"sales": {"passed": 1, "total": 2}, "guardrail": {"passed": 1, "total": 1}}


def test_threshold_boundary():
    assert meets_threshold(12, 15)
    assert not meets_threshold(11, 15)


# --- main


SETTINGS = Settings(
    llm_provider="groq", groq_api_key="fake", groq_model="agent-model", server_port=0,
    chroma_path="unused", seller_id="SELLER-001", judge_model="judge-model",
)


@pytest.fixture
def harness(monkeypatch, tmp_path):
    """Patch setup so `main` runs 15 scored cases + 1 known-gap against fakes."""
    cases = [_case(f"AE-{i:02d}", checks=[{"kind": "contains_all", "needles": ["fine"]}]) for i in range(1, 16)]
    cases.append(_case("AE-16", status="known_gap"))
    monkeypatch.setattr(agent_eval, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(agent_eval, "load_cases", lambda *paths: cases)
    monkeypatch.setattr(agent_eval, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(agent_eval, "CASE_DELAY_S", 0)

    def use(passing: int):
        replies = ["All fine."] * passing + ["Nope."] * (15 - passing) + ["Gap."]
        monkeypatch.setattr(agent_eval, "build_pipeline", lambda settings: _pipeline(replies))
        return tmp_path / "reports"

    return use


def test_exit_0_at_threshold_and_report_written(harness, capsys):
    reports = harness(12)
    assert agent_eval.main([]) == 0
    assert "RESULT: PASS" in capsys.readouterr().out
    [path] = reports.glob("*.json")
    report = json.loads(path.read_text())
    assert path.name.endswith(f"-{report['git_sha']}.json")
    assert {"run_at", "git_sha", "dirty", "agent_model", "judge_model", "temperature", "threshold", "score",
            "known_gap", "dimensions", "buckets", "latency_ms", "system_prompt_tokens", "cases"} <= report.keys()
    assert report["score"] == {"passed": 12, "scored": 15, "rate": 0.8}
    assert report["known_gap"]["total"] == 1
    assert [c["id"] for c in report["cases"]][-1] == "AE-16"
    case = report["cases"][0]
    assert {"id", "source_query", "bucket", "status", "passed", "dimensions", "answer", "retrieved_context",
            "trace", "checks", "groundedness", "verdict", "latency_ms", "system_prompt_tokens"} <= case.keys()


def test_exit_1_below_threshold(harness):
    harness(11)
    assert agent_eval.main(["--no-report"]) == 1


def test_no_report_writes_nothing(harness):
    reports = harness(15)
    assert agent_eval.main(["--no-report"]) == 0
    assert not reports.exists()


def test_case_filter_and_json(harness, capsys):
    harness(15)
    assert agent_eval.main(["--case", "AE-03", "--json", "--no-report"]) == 0
    [line] = capsys.readouterr().out.strip().splitlines()
    assert json.loads(line)["id"] == "AE-03"


def test_unknown_case_is_exit_2(harness):
    harness(15)
    assert agent_eval.main(["--case", "AE-99", "--no-report"]) == 2


def test_missing_api_key_is_exit_2(monkeypatch, capsys):
    monkeypatch.setattr(agent_eval, "load_settings", lambda: Settings(**{**SETTINGS.__dict__, "groq_api_key": None}))
    assert agent_eval.main(["--no-report"]) == 2
    assert "GROQ_API_KEY" in capsys.readouterr().out


def test_summary_system_prompt_tokens_mean_and_max():
    runs = [_run(_case("AE-01"), ALL_PASS, 1000), _run(_case("AE-02"), ALL_PASS, 2001)]
    assert summarize(runs)["system_prompt_tokens"] == {"mean": 1500, "max": 2001}


# --- rate limiting + resume


@pytest.fixture
def no_sleep(monkeypatch):
    async def instant(_seconds):
        return None

    monkeypatch.setattr(agent_eval.asyncio, "sleep", instant)


def _limited_harness(monkeypatch, replies):
    cases = [_case(f"AE-{i:02d}", checks=[{"kind": "contains_all", "needles": ["fine"]}]) for i in range(1, 5)]
    monkeypatch.setattr(agent_eval, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(agent_eval, "load_cases", lambda *paths: cases)
    monkeypatch.setattr(agent_eval, "build_pipeline", lambda settings: _pipeline(replies))
    monkeypatch.setattr(agent_eval, "CASE_DELAY_S", 0)


def test_rate_limited_case_retries_then_scores(monkeypatch, tmp_path, no_sleep, capsys):
    from seller_pulse.chat import RATE_LIMITED_REPLY

    monkeypatch.setattr(agent_eval, "REPORTS_DIR", tmp_path / "reports")
    _limited_harness(monkeypatch, [RATE_LIMITED_REPLY, "All fine.", "All fine.", "All fine.", "All fine."])
    assert agent_eval.main(["--no-report"]) == 0
    assert "retrying" in capsys.readouterr().out


def test_persistent_rate_limit_is_unscored_exit_2_and_stops_after_streak(monkeypatch, tmp_path, no_sleep, capsys):
    from seller_pulse.chat import RATE_LIMITED_REPLY

    reports = tmp_path / "reports"
    monkeypatch.setattr(agent_eval, "REPORTS_DIR", reports)
    # AE-01 fine; AE-02 and AE-03 limited through their retry; AE-04 is skipped by the streak rule.
    _limited_harness(monkeypatch, ["All fine."] + [RATE_LIMITED_REPLY] * 4 + ["All fine."])
    assert agent_eval.main([]) == 2
    [path] = reports.glob("*.json")
    report = json.loads(path.read_text())
    assert report["rate_limited"] == ["AE-02", "AE-03", "AE-04"]
    assert [c["id"] for c in report["cases"]] == ["AE-01"]
    assert report["score"] == {"passed": 1, "scored": 1, "rate": 1.0}
    assert "--resume" in capsys.readouterr().out


def test_resume_runs_only_missing_cases_and_merges(monkeypatch, tmp_path, no_sleep):
    from seller_pulse.chat import RATE_LIMITED_REPLY

    reports = tmp_path / "reports"
    monkeypatch.setattr(agent_eval, "REPORTS_DIR", reports)
    _limited_harness(monkeypatch, ["All fine."] + [RATE_LIMITED_REPLY] * 4)
    assert agent_eval.main([]) == 2
    [first] = reports.glob("*.json")

    _limited_harness(monkeypatch, ["All fine."] * 3)  # exactly the three unscored cases
    monkeypatch.setattr(agent_eval, "REPORTS_DIR", tmp_path / "reports2")
    assert agent_eval.main(["--resume", str(first)]) == 0
    [second] = (tmp_path / "reports2").glob("*.json")
    report = json.loads(second.read_text())
    assert [c["id"] for c in report["cases"]] == ["AE-01", "AE-02", "AE-03", "AE-04"]
    assert report["rate_limited"] == []
    assert report["score"] == {"passed": 4, "scored": 4, "rate": 1.0}


def test_resume_with_unreadable_report_is_exit_2(monkeypatch, tmp_path):
    _limited_harness(monkeypatch, [])
    assert agent_eval.main(["--resume", str(tmp_path / "missing.json"), "--no-report"]) == 2


# --- alternate case file + repeat (pt-01)


def _two_case_harness(monkeypatch, tmp_path, replies):
    """Two scored cases, `load_cases` spied; returns (seen paths, reports dir, case file, queries file)."""
    cases = [_case(f"AE-{i:02d}", checks=[{"kind": "contains_all", "needles": ["fine"]}]) for i in (1, 2)]
    seen = []

    def spy(cases_path, queries_path):
        seen.append((cases_path, queries_path))
        return cases

    case_file, queries_file = tmp_path / "holdout.jsonl", tmp_path / "holdout_queries.jsonl"
    case_file.write_text("")
    queries_file.write_text("")
    monkeypatch.setattr(agent_eval, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(agent_eval, "load_cases", spy)
    monkeypatch.setattr(agent_eval, "build_pipeline", lambda settings: _pipeline(replies))
    monkeypatch.setattr(agent_eval, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(agent_eval, "CASE_DELAY_S", 0)
    return seen, tmp_path / "reports", case_file, queries_file


def test_cases_and_queries_flags_load_the_given_files_and_are_recorded(monkeypatch, tmp_path):
    seen, reports, case_file, queries_file = _two_case_harness(monkeypatch, tmp_path, ["All fine."] * 2)
    assert agent_eval.main(["--cases", str(case_file), "--queries", str(queries_file)]) == 0
    assert seen == [(case_file, queries_file)]
    [path] = reports.glob("*.json")
    report = json.loads(path.read_text())
    assert report["cases_path"] == str(case_file.resolve())
    assert report["queries_path"] == str(queries_file.resolve())
    assert report["repeat"] == 1


def test_default_case_file_is_recorded_relative(harness):
    reports = harness(15)
    agent_eval.main([])
    [path] = reports.glob("*.json")
    assert json.loads(path.read_text())["cases_path"] == "data/synthetic_queries/agent_cases.jsonl"


@pytest.mark.parametrize("flag", ["--cases", "--queries"])
def test_missing_case_or_queries_file_is_exit_2(monkeypatch, tmp_path, capsys, flag):
    _two_case_harness(monkeypatch, tmp_path, [])
    assert agent_eval.main([flag, str(tmp_path / "nope.jsonl"), "--no-report"]) == 2
    assert "nope.jsonl" in capsys.readouterr().out


def test_real_loader_reads_an_alternate_case_file(monkeypatch, tmp_path, capsys):
    """No spy: `--cases` reaches `cases.load_cases`, which parses the given file."""
    from seller_pulse.evals.cases import DEFAULT_AGENT_CASES_PATH

    first = DEFAULT_AGENT_CASES_PATH.read_text(encoding="utf-8").splitlines()[0]
    case_file = tmp_path / "holdout.jsonl"
    case_file.write_text(first + "\n")
    monkeypatch.setattr(agent_eval, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(agent_eval, "build_pipeline", lambda settings: _pipeline(["All fine."]))
    monkeypatch.setattr(agent_eval, "CASE_DELAY_S", 0)
    agent_eval.main(["--cases", str(case_file), "--json", "--no-report"])
    [line] = capsys.readouterr().out.strip().splitlines()
    assert json.loads(line)["id"] == json.loads(first)["id"]


def test_repeat_keeps_every_sample_and_scores_by_majority(monkeypatch, tmp_path):
    # AE-01: pass, fail, pass → majority PASS; AE-02: fail, fail, pass → majority FAIL.
    replies = ["All fine.", "Nope.", "All fine.", "Nope.", "Nope.", "All fine."]
    _, reports, _, _ = _two_case_harness(monkeypatch, tmp_path, replies)
    assert agent_eval.main(["--repeat", "3"]) == 1  # 1/2 is below the 80% bar
    [path] = reports.glob("*.json")
    report = json.loads(path.read_text())
    assert report["repeat"] == 3
    assert report["score"] == {"passed": 1, "scored": 2, "rate": 0.5}
    ae01, ae02 = report["cases"]
    assert [len(ae01["samples"]), ae01["sample_passes"], ae01["passed"]] == [3, 2, True]
    assert [len(ae02["samples"]), ae02["sample_passes"], ae02["passed"]] == [3, 1, False]
    assert [s["passed"] for s in ae01["samples"]] == [True, False, True]
    assert ae01["dimensions"]["accuracy"] == "pass" and ae02["dimensions"]["accuracy"] == "fail"


def test_repeat_json_lines_carry_the_sample_number(monkeypatch, tmp_path, capsys):
    _two_case_harness(monkeypatch, tmp_path, ["All fine."] * 4)
    assert agent_eval.main(["--repeat", "2", "--json", "--no-report"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert [(line["id"], line["sample"]) for line in lines] == [("AE-01", 1), ("AE-01", 2), ("AE-02", 1), ("AE-02", 2)]


def test_majority_tie_fails_and_dimensions_ignore_na():
    case = _case()
    passing = _run(case, ALL_PASS)
    failing = _run(case, {**ALL_PASS, "accuracy": "fail", "tool_use": "n/a"})
    tie = agent_eval.CaseResult([passing, failing])
    assert not tie.passed
    assert tie.dimensions["tool_use"] == "pass"  # the n/a sample doesn't vote
    assert tie.dimensions["accuracy"] == "fail"  # 1/2 is not a majority
    assert agent_eval.CaseResult([passing]).passed


@pytest.mark.parametrize("value", ["0", "x"])
def test_bad_repeat_is_exit_2(monkeypatch, tmp_path, value):
    _two_case_harness(monkeypatch, tmp_path, [])
    assert agent_eval.main(["--repeat", value, "--no-report"]) == 2


def test_resume_refuses_a_report_from_another_case_file(monkeypatch, tmp_path, capsys):
    _, reports, case_file, _ = _two_case_harness(monkeypatch, tmp_path, ["All fine."] * 2)
    assert agent_eval.main([]) == 0  # the default case file
    [report] = reports.glob("*.json")
    assert agent_eval.main(["--cases", str(case_file), "--resume", str(report), "--no-report"]) == 2
    assert "cannot resume" in capsys.readouterr().out
