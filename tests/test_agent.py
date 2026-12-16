"""Agent-loop tests with the scripted MockLLM. These verify the harness, not model quality."""
import json

from agent import Limits, run_task
from evaluation.evaluate import score_trace
from evaluation.reference_solutions import solve
from llm import MockLLM
from tests.conftest import load_dev_task

REVENUE_SCRIPT = [
    ("inspect_dataset", {"dataset_id": "sales"}),
    ("run_analysis", {"source": "sales", "operation": "cast", "column": "status", "to": "lowercase"}),
    ("run_analysis", {"source": "r1", "operation": "filter", "column": "status", "operator": "==", "value": "completed"}),
    ("run_analysis", {"source": "r2", "operation": "date_filter", "column": "order_date", "start": "2025-09-01", "end": "2025-09-30"}),
    ("run_analysis", {"source": "r3", "operation": "derive", "new_column": "revenue", "expression": "quantity * unit_price"}),
    ("run_analysis", {"source": "r4", "operation": "groupby", "by": ["status"], "aggregations": [{"column": "revenue", "func": "sum", "as": "total"}]}),
]


def answer_from_last(obs, i):
    """After the groupby, read the total from the observation and answer with it."""
    if i == len(REVENUE_SCRIPT) and obs and obs.get("data"):
        return ("final_answer", {"value": f"{obs['data'][0]['total']:.2f}", "explanation": "sum of revenue", "evidence_result_id": obs["result_id"]})
    return None


def test_baseline_solves_basic_task_and_trace_is_complete():
    task = load_dev_task("dev-001")
    trace = run_task(task, "A", MockLLM(REVENUE_SCRIPT, react=answer_from_last), run_id="t1")
    assert trace.stop_reason == "final_answer"
    row = score_trace(task, json.loads(trace.to_json()))
    assert row["correct"] and row["constraints_satisfied"] and row["success"]
    assert row["tool_calls"] == 7 and row["invalid_calls"] == 0
    assert all("observation" in s for s in json.loads(trace.to_json())["steps"])


def test_wrong_pipeline_fails_constraint_check():
    task = load_dev_task("dev-001")
    script = [("run_analysis", {"source": "sales", "operation": "derive", "new_column": "revenue", "expression": "quantity * unit_price"}),
              ("run_analysis", {"source": "r1", "operation": "groupby", "by": ["country"], "aggregations": [{"column": "revenue", "func": "sum", "as": "total"}]}),
              ("final_answer", {"value": "123", "explanation": "guess", "evidence_result_id": "r2"})]
    trace = run_task(task, "A", MockLLM(script), run_id="t2")
    row = score_trace(task, json.loads(trace.to_json()))
    assert not row["correct"] and not row["constraints_satisfied"]
    assert "DATE_RANGE_NOT_APPLIED" in row["constraint_issues"]


def test_transient_failure_is_injected_once_and_recovery_is_measured():
    task = load_dev_task("dev-010")
    script = [("inspect_dataset", {"dataset_id": "sales"})] + REVENUE_SCRIPT[1:2] + REVENUE_SCRIPT[1:]  # repeat the failed call

    def react(obs, i):
        if obs and obs.get("data") and obs.get("operation") == "groupby":
            return ("final_answer", {"value": f"{obs['data'][0]['total']:.2f}", "explanation": "x", "evidence_result_id": obs["result_id"]})
        return None

    trace = run_task({**task, "constraints": {**task["constraints"]}}, "A", MockLLM(script, react=react), run_id="t3")
    assert trace.injection_events and trace.injection_events[0]["type"] == "transient_failure"
    failed = [s for s in trace.steps if s.tool_call and not s.ok]
    assert len(failed) == 1 and failed[0].error_code == "TOOL_UNAVAILABLE"
    row = score_trace(task, json.loads(trace.to_json()))
    assert row["recovered"] is True and row["steps_to_recover"] == 1


def test_repeated_identical_failure_stops_the_run():
    task = load_dev_task("dev-002")
    bad = ("run_analysis", {"source": "sales", "operation": "filter", "column": "nope", "operator": "==", "value": "x"})
    trace = run_task(task, "A", MockLLM([bad, bad, bad, bad, bad]), run_id="t4", limits=Limits(max_identical_failures=3))
    assert trace.stop_reason == "repeated_identical_failure"
    assert trace.totals["tool_calls"] == 3


def test_tool_call_limit_is_enforced():
    task = load_dev_task("dev-002")
    script = [("inspect_dataset", {"dataset_id": "sales"})] * 20
    trace = run_task(task, "A", MockLLM(script), run_id="t5", limits=Limits(max_tool_calls=5))
    assert trace.stop_reason == "tool_call_limit" and trace.totals["tool_calls"] == 5


def test_self_correcting_loop_uses_validator_feedback():
    """Condition B: a wrong AOV ranking (Malta, < 100 orders) is caught; the mock then applies the fix."""
    task = load_dev_task("dev-004")
    pipeline = [
        ("run_analysis", {"source": "sales", "operation": "cast", "column": "status", "to": "lowercase"}),
        ("run_analysis", {"source": "r1", "operation": "filter", "column": "status", "operator": "==", "value": "completed"}),
        ("run_analysis", {"source": "r2", "operation": "date_filter", "column": "order_date", "start": "2025-01-01", "end": "2025-12-31"}),
        ("run_analysis", {"source": "r3", "operation": "derive", "new_column": "revenue", "expression": "quantity * unit_price"}),
        ("run_analysis", {"source": "r4", "operation": "groupby", "by": ["country"],
                          "aggregations": [{"column": "revenue", "func": "sum", "as": "rev"}, {"column": "order_id", "func": "nunique", "as": "orders"}]}),
        ("run_analysis", {"source": "r5", "operation": "derive", "new_column": "aov", "expression": "rev / orders"}),
        ("run_analysis", {"source": "r6", "operation": "sort", "by": ["aov"], "descending": True}),
        ("validate_result", {"result_id": "r7", "claimed_answer": "Malta"}),
        # feedback says Malta is below the minimum -> apply the min-order filter and re-validate
        ("run_analysis", {"source": "r7", "operation": "filter", "column": "orders", "operator": ">=", "value": 100}),
        ("validate_result", {"result_id": "r8", "claimed_answer": "Netherlands"}),
        ("final_answer", {"value": "Netherlands", "explanation": "highest aov among countries with >= 100 orders", "evidence_result_id": "r8"}),
    ]
    trace = run_task(task, "B", MockLLM(pipeline), run_id="t6")
    steps = json.loads(trace.to_json())["steps"]
    v1 = steps[7]["observation"]
    assert not v1["valid"] and any(i["code"] == "MIN_ORDER_COUNT_VIOLATION" for i in v1["issues"])
    v2 = steps[9]["observation"]
    assert v2["valid"], v2
    row = score_trace(task, json.loads(trace.to_json()))
    assert row["success"] and row["validate_calls"] == 2 and row["validate_failures"] == 1
    assert solve(task) == "Netherlands"


def test_textual_final_answer_is_parsed_as_a_call():
    from agent import parse_text_final_answer
    assert parse_text_final_answer('final_answer(value="300", explanation="dupes", evidence_result_id="r2")') == \
        {"value": "300", "explanation": "dupes", "evidence_result_id": "r2"}
    assert parse_text_final_answer("I will call final_answer(value='Germany', explanation='top')") == {"value": "Germany", "explanation": "top"}
    assert parse_text_final_answer("Let me compute the revenue first.") is None
    task = load_dev_task("dev-001")
    script = [("inspect_dataset", {"dataset_id": "sales"})]
    llm = MockLLM(script, react=lambda obs, i: None)
    llm.text_after_script = 'final_answer(value="12.5", explanation="written as text", evidence_result_id="r0")'
    trace = run_task(task, "A", llm, run_id="t-text")
    assert trace.stop_reason == "final_answer" and trace.final["value"] == "12.5" and trace.totals["text_final_answers"] == 1


def test_validator_accepts_row_count_as_line_count():
    from tools.registry import Toolbox
    task = {"id": "x", "dataset": "sales", "question": "How many rows have a missing country?",
            "constraints": {"metric": "lines"}, "injection": None}
    box = Toolbox(task, "B", run_id="t-rows")
    obs = box.call("run_analysis", {"source": "sales", "operation": "filter", "column": "country", "operator": "is_missing"})
    ok = box.call("validate_result", {"result_id": obs["result_id"], "claimed_answer": str(obs["rows"])})
    bad = box.call("validate_result", {"result_id": obs["result_id"], "claimed_answer": "999"})
    assert "METRIC_MISMATCH" not in [i["code"] for i in ok["issues"]]
    assert "METRIC_MISMATCH" in [i["code"] for i in bad["issues"]]
