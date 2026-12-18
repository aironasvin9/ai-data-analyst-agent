"""The readable terminal output must not crash on any step shape and must state the verdict."""
import pretty
from agent import Step, Trace


def _step(turn, name, args, obs, ok=True, code=None):
    return Step(turn=turn, assistant_text="", tool_call={"name": name, "arguments": args}, ok=ok, error_code=code,
                observation=obs, latency_ms=1200, prompt_tokens=10, completion_tokens=5)


def test_pretty_prints_every_step_kind_and_verdict(capsys):
    task = {"id": "t-1", "question": "Total revenue?"}
    pretty.print_header(task, "B", "mock", expected=100.0)
    steps = [
        _step(1, "inspect_dataset", {"dataset_id": "sales"},
              {"rows": 30300, "columns": [{"name": "a"}, {"name": "b"}], "duplicate_rows": 300}),
        _step(2, "run_analysis", {"source": "sales", "operation": "filter", "column": "a", "operator": ">", "value": 0},
              {"result_id": "r1", "rows": 10, "data": [], "warnings": ["w"]}),
        _step(3, "run_analysis", {"source": "r1", "operation": "groupby", "by": [], "aggregations": [{"column": "a", "func": "sum", "as": "t"}]},
              {"result_id": "r2", "rows": 1, "data": [{"t": 100.0}], "warnings": []}),
        _step(4, "run_analysis", {"source": "r1"}, {"error": "MISSING_ARGUMENT", "message": "needs operation", "hint": "add it"},
              ok=False, code="MISSING_ARGUMENT"),
        _step(5, "validate_result", {"result_id": "r2", "claimed_answer": "90"},
              {"valid": False, "issues": [{"code": "METRIC_MISMATCH", "message": "m", "suggestion": "s"}]}),
        _step(6, "validate_result", {"result_id": "r2", "claimed_answer": "100"}, {"valid": True, "checks_run": ["a", "b"]}),
        _step(7, "generate_chart", {"result_id": "r2", "chart_type": "bar"}, {"chart_path": "x.png"}),
        Step(turn=8, assistant_text="thinking...", tool_call=None, ok=True, error_code=None, observation=None,
             latency_ms=100, prompt_tokens=1, completion_tokens=1),
        _step(9, "final_answer", {"value": "100", "explanation": "e", "evidence_result_id": "r2"}, {"status": "ok"}),
    ]
    for s in steps:
        pretty.print_step(s)
    trace = Trace(run_id="r", task_id="t-1", condition="B", model="mock", prompt_version="v4", seed=0, started_at="",
                  limits={}, stop_reason="final_answer", final={"value": "100", "explanation": "e"},
                  totals={"tool_calls": 9, "invalid_calls": 1, "failed_calls": 1, "prompt_tokens": 1000, "wall_seconds": 3})
    pretty.print_result(trace, {"expected": 100.0, "answer": "100", "correct": True, "constraints_satisfied": True,
                                "constraint_issues": "", "recovered": None})
    out = capsys.readouterr().out
    assert "CORRECT" in out and "VALID" in out and "METRIC_MISMATCH" in out and "MISSING_ARGUMENT" in out
    assert "30 300 rows" in out and "t=100.00" in out

    pretty.print_result(Trace(run_id="r", task_id="t", condition="A", model="m", prompt_version="v4", seed=0, started_at="",
                              limits={}, stop_reason="tool_call_limit", final=None, totals={}),
                        {"expected": "UNANSWERABLE", "answer": None, "correct": False, "constraints_satisfied": True,
                         "constraint_issues": "", "recovered": None})
    assert "NO ANSWER" in capsys.readouterr().out


def test_scoreboard_prints_all_conditions(capsys):
    summary = [{"condition": "A", "runs": 2, "task_completion": "1/2 (50.0%)", "answer_correct": "1/2 (50.0%)",
                "mean_tool_calls": 5.0, "mean_prompt_tokens": 12345},
               {"condition": "Z", "runs": 2, "task_completion": "n/a (no result to check)", "answer_correct": "0/2 (0.0%)",
                "mean_tool_calls": 1.0, "mean_prompt_tokens": 400}]
    tiers = [{"tier": "basic", "condition": "A", "runs": 2, "task_completion": "1/2 (50.0%)"},
             {"tier": "basic", "condition": "Z", "runs": 2, "task_completion": "n/a"}]
    pretty.print_scoreboard("dev", summary, tiers, model="mock")
    out = capsys.readouterr().out
    assert "50.0%  (1/2)" in out and "n/a" in out and "12 345" in out and "basic" in out
