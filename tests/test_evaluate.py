"""End-to-end run of the evaluation harness with the mock model (checks plumbing, not model quality)."""
from evaluation.evaluate import run_split, summarise, by_tier, rescore
from llm import MockLLM


def test_run_split_writes_traces_and_summaries(tmp_path):
    def factory(seed: int):
        return MockLLM([("inspect_dataset", {"dataset_id": "sales"})])  # never answers -> all fail, but traces exist

    rows = run_split("dev", ["A", "B"], 1, factory, task_filter=["dev-001", "dev-010"], out_dir=tmp_path)
    assert len(rows) == 4
    assert all(not r["success"] for r in rows)
    assert (tmp_path / "A" / "dev-001_run1.json").exists()
    # second call resumes from cached traces
    rows2 = run_split("dev", ["A", "B"], 1, factory, task_filter=["dev-001", "dev-010"], out_dir=tmp_path)
    assert [r["run_id"] for r in rows2] == [r["run_id"] for r in rows]
    summary = summarise(rescore("dev", out_dir=tmp_path))
    assert {s["condition"] for s in summary} == {"A", "B"}
    assert summary[0]["task_completion"].startswith("0/2")
    assert any(t["tier"] == "recovery" for t in by_tier(rows))


def test_refusal_scoring_and_task_lookup():
    from evaluation.evaluate import find_task, load_tasks, score_trace
    from evaluation.reference_solutions import compare, is_refusal
    assert compare("UNANSWERABLE", "cannot be answered", "refusal")["correct"]
    assert not compare("UNANSWERABLE", "12345.67", "refusal")["correct"]
    assert is_refusal("The dataset has no shipping_cost column") and not is_refusal("Germany")
    final = load_tasks("final")
    assert len(final) == 58 and sum(t["tier"] == "unanswerable" for t in final) >= 0.2 * len(final)
    assert find_task("test-037")["answer_type"] == "refusal" and find_task("dev-001")["id"] == "dev-001"
    task = find_task("test-037")
    trace = {"condition": "A", "run_id": "x-run1", "model": "m", "final": {"value": "cannot be answered", "explanation": "no column"},
             "evaluation_checks": {}, "steps": [], "totals": {}}
    row = score_trace(task, trace)
    assert row["unanswerable"] and row["refused"] and row["correct"] and row["success"]
    trace["final"]["value"] = "42.5"
    row = score_trace(task, trace)
    assert not row["correct"] and not row["refused"]
