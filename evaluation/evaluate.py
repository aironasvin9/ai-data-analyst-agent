"""Run an experiment and score it.

    python -m evaluation.evaluate run   --split dev --conditions A B --runs 1
    python -m evaluation.evaluate score --split dev

`run` executes every task of a split under each condition, writes one trace per run to
results/traces/<split>/<condition>/<task>_run<k>.json (skipping existing traces, so it resumes),
and appends scores. `score` rescans the traces and writes results/metrics_<split>.csv (one row per run),
results/summary_<split>.csv (per condition) and figures under results/figures/.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from config import FIGURES_DIR, RESULTS_DIR, TRACES_DIR, settings
from evaluation.reference_solutions import compare, solve

ROOT = Path(__file__).resolve().parents[1]
NUMERIC_TOL = {"rel_tol": 0.005, "abs_tol": 0.01}


def load_tasks(split: str) -> list[dict]:
    path = ROOT / "evaluation" / f"{split}_tasks.json"
    return json.loads(path.read_text())


def score_trace(task: dict, trace: dict) -> dict[str, Any]:
    expected = solve(task)
    final = trace.get("final") or {}
    answered = bool(final)
    cmp = compare(expected, final.get("value"), task["answer_type"], **NUMERIC_TOL) if answered else {"correct": False, "detail": "no final_answer"}
    checks = trace.get("evaluation_checks") or {}
    has_constraints = bool(task.get("constraints"))
    constraints_ok = checks.get("constraints_satisfied", False) if has_constraints else True
    success = bool(cmp["correct"] and constraints_ok)
    steps = trace.get("steps", [])
    totals = trace.get("totals", {})
    # recovery after injected failures
    events = trace.get("injection_events", [])
    recovered = None
    steps_to_recover = None
    if events:
        ev = events[0]
        idx = ev["call_index"]  # 1-based index of the tool call that was perturbed
        tool_steps = [s for s in steps if s.get("tool_call")]
        after = tool_steps[idx:] if ev["type"] != "misleading_schema" else tool_steps[idx:]
        recovered = False
        for k, s in enumerate(after, start=1):
            if ev["type"] == "misleading_schema":
                # recovered when a run_analysis call that uses unit_price succeeds
                tc = s["tool_call"]
                if s["ok"] and tc["name"] == "run_analysis" and "unit_price" in json.dumps(tc["arguments"]):
                    recovered, steps_to_recover = True, k
                    break
            elif s["ok"] and s["tool_call"]["name"] == ev["tool"]:
                recovered, steps_to_recover = True, k
                break
    # validator usage (condition B)
    validate_calls = sum(1 for s in steps if s.get("tool_call") and s["tool_call"]["name"] == "validate_result")
    validate_failures = sum(1 for s in steps if s.get("tool_call") and s["tool_call"]["name"] == "validate_result"
                            and s["ok"] and isinstance(s.get("observation"), dict) and not s["observation"].get("valid", True))
    return {
        "task_id": task["id"], "tier": task["tier"], "condition": trace["condition"], "run_id": trace["run_id"],
        "model": trace["model"], "seed": trace.get("seed", 0), "answer_type": task["answer_type"],
        "expected": expected if not isinstance(expected, list) else ", ".join(expected),
        "answer": final.get("value"), "answered": answered, "correct": bool(cmp["correct"]), "compare_detail": cmp["detail"],
        "constraints_evaluated": has_constraints and checks.get("evaluated", False),
        "constraints_satisfied": constraints_ok, "constraint_issues": ";".join(checks.get("constraint_issues", [])),
        "success": success, "stop_reason": trace.get("stop_reason"),
        "model_turns": totals.get("model_turns", 0), "tool_calls": totals.get("tool_calls", 0),
        "invalid_calls": totals.get("invalid_calls", 0), "failed_calls": totals.get("failed_calls", 0),
        "validate_calls": validate_calls, "validate_failures": validate_failures,
        "injected": bool(events), "injection_type": events[0]["type"] if events else "",
        "recovered": recovered, "steps_to_recover": steps_to_recover,
        "prompt_tokens": totals.get("prompt_tokens", 0), "completion_tokens": totals.get("completion_tokens", 0),
        "estimated_cost_eur": totals.get("estimated_cost_eur", 0.0), "wall_seconds": totals.get("wall_seconds", 0.0),
        "llm_error": trace.get("error"),
    }


def run_split(split: str, conditions: list[str], runs: int, llm_factory, task_filter: list[str] | None = None,
              limits=None, out_dir: Path | None = None) -> list[dict]:
    from agent import run_task

    out_dir = out_dir or TRACES_DIR / split
    tasks = [t for t in load_tasks(split) if not task_filter or t["id"] in task_filter]
    scored: list[dict] = []
    total = len(tasks) * len(conditions) * runs
    done = 0
    for cond in conditions:
        for k in range(1, runs + 1):
            for t in tasks:
                done += 1
                path = out_dir / cond / f"{t['id']}_run{k}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    trace = json.loads(path.read_text())
                    status = "cached"
                else:
                    llm = llm_factory(seed=k - 1)
                    trace_obj = run_task(t, cond, llm, run_id=f"{split}-{cond}-{t['id']}-run{k}", limits=limits, seed=k - 1)
                    path.write_text(trace_obj.to_json())
                    trace = json.loads(trace_obj.to_json())
                    status = "ran"
                row = score_trace(t, trace)
                scored.append(row)
                # "completed" = correct answer AND constraint checks pass on the cited result;
                # condition Z never produces a result, so completion is not defined there.
                completed = "n/a" if cond == "Z" else row["success"]
                print(f"[{done}/{total}] {cond} {t['id']} run{k}: {status:6s} correct={row['correct']} completed={completed} "
                      f"answer={row['answer']!r} expected={row['expected']!r} calls={row['tool_calls']} stop={row['stop_reason']}",
                      file=sys.stderr, flush=True)
    return scored


def rescore(split: str, out_dir: Path | None = None) -> list[dict]:
    out_dir = out_dir or TRACES_DIR / split
    tasks = {t["id"]: t for t in load_tasks(split)}
    rows = []
    for path in sorted(out_dir.glob("*/*.json")):
        trace = json.loads(path.read_text())
        if trace["task_id"] in tasks:
            rows.append(score_trace(tasks[trace["task_id"]], trace))
    return rows


def _rate(num: int, den: int) -> str:
    return f"{num}/{den} ({100 * num / den:.1f}%)" if den else "n/a"


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    for cond in sorted({r["condition"] for r in rows}):
        rs = [r for r in rows if r["condition"] == cond]
        n = len(rs)
        numeric = [r for r in rs if r["answer_type"] == "number"]
        cons = [r for r in rs if r["constraints_evaluated"]]
        inj = [r for r in rs if r["injected"]]
        calls = sum(r["tool_calls"] for r in rs)
        out.append({
            "condition": cond, "runs": n,
            # completion = correct AND constraint checks on the cited result; undefined for the closed-book condition
            "task_completion": "n/a (no result to check)" if cond == "Z" else _rate(sum(r["success"] for r in rs), n),
            "answer_correct": _rate(sum(r["correct"] for r in rs), n),
            "numerical_accuracy": _rate(sum(r["correct"] for r in numeric), len(numeric)),
            "constraint_satisfaction": _rate(sum(r["constraints_satisfied"] for r in cons), len(cons)),
            "error_recovery": _rate(sum(bool(r["recovered"]) for r in inj), len(inj)),
            "answered": _rate(sum(r["answered"] for r in rs), n),
            "invalid_action_rate": _rate(sum(r["invalid_calls"] for r in rs), calls),
            "mean_tool_calls": round(calls / n, 2) if n else 0,
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in rs) / n) if n else 0,
            "mean_completion_tokens": round(sum(r["completion_tokens"] for r in rs) / n) if n else 0,
            "mean_wall_seconds": round(sum(r["wall_seconds"] for r in rs) / n, 1) if n else 0,
            "total_cost_eur": round(sum(r["estimated_cost_eur"] for r in rs), 4),
        })
    return out


def by_tier(rows: list[dict]) -> list[dict]:
    out = []
    for tier in ["basic", "multi_step", "data_quality", "recovery"]:
        for cond in sorted({r["condition"] for r in rows}):
            rs = [r for r in rows if r["condition"] == cond and r["tier"] == tier]
            if rs:
                out.append({"tier": tier, "condition": cond, "runs": len(rs),
                            "task_completion": "n/a" if cond == "Z" else _rate(sum(r["success"] for r in rs), len(rs)),
                            "answer_correct": _rate(sum(r["correct"] for r in rs), len(rs)),
                            "mean_tool_calls": round(sum(r["tool_calls"] for r in rs) / len(rs), 2)})
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def make_figures(rows: list[dict], split: str) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    conds = sorted({r["condition"] for r in rows})
    tiers = ["basic", "multi_step", "data_quality", "recovery"]
    paths = []
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / max(len(conds), 1)
    for i, cond in enumerate(conds):
        vals = []
        for tier in tiers:
            rs = [r for r in rows if r["condition"] == cond and r["tier"] == tier]
            vals.append(100 * sum(r["success"] for r in rs) / len(rs) if rs else 0)
        ax.bar([x + i * width for x in range(len(tiers))], vals, width, label=f"Condition {cond}")
    ax.set_xticks([x + width * (len(conds) - 1) / 2 for x in range(len(tiers))])
    ax.set_xticklabels(tiers)
    ax.set_ylabel("task completion (%)")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.set_title(f"Task completion by tier ({split})")
    fig.tight_layout()
    p = FIGURES_DIR / f"completion_by_tier_{split}.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths.append(p)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([[r["tool_calls"] for r in rows if r["condition"] == c] for c in conds], tick_labels=[f"Condition {c}" for c in conds])
    ax.set_ylabel("tool calls per task")
    ax.set_title(f"Tool calls per task ({split})")
    fig.tight_layout()
    p = FIGURES_DIR / f"tool_calls_{split}.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths.append(p)
    return paths


def report(rows: list[dict], split: str) -> None:
    write_csv(rows, RESULTS_DIR / f"metrics_{split}.csv")
    summary = summarise(rows)
    write_csv(summary, RESULTS_DIR / f"summary_{split}.csv")
    write_csv(by_tier(rows), RESULTS_DIR / f"summary_by_tier_{split}.csv")
    for s in summary:
        print(json.dumps(s, indent=1))
    for t in by_tier(rows):
        print(t)
    if rows:
        for p in make_figures(rows, split):
            print("figure:", p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--split", default="dev")
    r.add_argument("--conditions", nargs="+", default=["A", "B"])
    r.add_argument("--runs", type=int, default=1)
    r.add_argument("--tasks", nargs="*", help="only these task ids")
    r.add_argument("--model", default=None)
    s = sub.add_parser("score")
    s.add_argument("--split", default="dev")
    a = ap.parse_args()
    if a.cmd == "run":
        from llm import make_llm

        def factory(seed: int):
            return make_llm(model=a.model or settings.llm_model, seed=seed)

        rows = run_split(a.split, a.conditions, a.runs, factory, a.tasks)
        report(rescore(a.split), a.split)
    else:
        report(rescore(a.split), a.split)


if __name__ == "__main__":
    main()
