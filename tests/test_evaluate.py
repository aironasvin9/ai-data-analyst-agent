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
