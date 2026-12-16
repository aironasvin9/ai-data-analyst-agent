"""Paired analysis of a split: condition X vs Y per task, bootstrap confidence interval, sign test, overhead, figures.

    python -m evaluation.analyze --split test            # A vs B (mid-term set)
    python -m evaluation.analyze --split final           # A vs B, plus A vs V and V vs B when V was run, plus refusals
    python -m evaluation.analyze --split final-14b       # the same for the tagged results folder (second model)

Reads results/metrics_<split>.csv (written by evaluate.py), uses run 1 for the main comparison and reports
run-to-run agreement for tasks that have a run 2. Writes results/analysis_<split>.md and figures.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics as st
from collections import Counter
from math import comb

from config import FIGURES_DIR, RESULTS_DIR, TRACES_DIR

TIERS = ["basic", "multi_step", "data_quality", "recovery", "unanswerable", "novel"]
LABEL = {"Z": "Z: closed-book", "A": "A: baseline", "B": "B: with validate_result", "V": "V: validator verdict only"}
COLOR = {"Z": "#b3b3b3", "A": "#8da0cb", "B": "#fc8d62", "V": "#66c2a5"}


def tb(v) -> bool:
    return str(v) == "True"


def load(split: str) -> list[dict]:
    with open(RESULTS_DIR / f"metrics_{split}.csv", newline="") as f:
        return list(csv.DictReader(f))


def rate(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.1f}%)" if d else "n/a"


def paired(X: dict, Y: dict, x: str, y: str, n_boot: int, seed: int) -> tuple[list[str], dict]:
    """Paired comparison of two conditions on the tasks both ran. Returns markdown lines and the outcome sets."""
    tasks = sorted(set(X) & set(Y))
    n = len(tasks)
    out = [f"## Task completion: {LABEL[x]} vs {LABEL[y]} ({n} tasks)\n"]
    sx, sy = sum(tb(X[t]["success"]) for t in tasks), sum(tb(Y[t]["success"]) for t in tasks)
    out.append(f"- {x}: {rate(sx, n)}; {y}: {rate(sy, n)}; difference {y}−{x} = {100 * (sy - sx) / n:+.1f} points\n")
    only_x = [t for t in tasks if tb(X[t]["success"]) and not tb(Y[t]["success"])]
    only_y = [t for t in tasks if tb(Y[t]["success"]) and not tb(X[t]["success"])]
    both = [t for t in tasks if tb(X[t]["success"]) and tb(Y[t]["success"])]
    neither = [t for t in tasks if not tb(X[t]["success"]) and not tb(Y[t]["success"])]
    out.append(f"- Paired by task: both {len(both)}, only {x} {len(only_x)} {only_x}, only {y} {len(only_y)} {only_y}, neither {len(neither)}\n")
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        s = [rng.choice(tasks) for _ in tasks]
        diffs.append((sum(tb(Y[t]["success"]) for t in s) - sum(tb(X[t]["success"]) for t in s)) / n)
    diffs.sort()
    lo, hi = diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]
    out.append(f"- Bootstrap over tasks ({n_boot} resamples): 95% CI of the difference [{100 * lo:+.1f}, {100 * hi:+.1f}] points; "
               f"share of resamples with {y} ≤ {x}: {sum(d <= 0 for d in diffs) / n_boot:.3f}\n")
    k, m = len(only_y), len(only_x) + len(only_y)
    p = sum(comb(m, i) for i in range(k, m + 1)) / 2 ** m if m else float("nan")
    out.append(f"- Exact sign test on the {m} discordant tasks: {k} favour {y}, one-sided p = {p:.3f}\n")
    cx = sum(tb(X[t]["correct"]) for t in tasks); cy = sum(tb(Y[t]["correct"]) for t in tasks)
    out.append(f"- Correct answer (independent of the validator): {x} {rate(cx, n)}; {y} {rate(cy, n)}\n")
    return out, {"tasks": tasks, "both": both, "only_x": only_x, "only_y": only_y, "neither": neither}


def analyze(split: str, n_boot: int = 10000, seed: int = 1) -> str:
    rows = load(split)
    r1 = [r for r in rows if r["run_id"].endswith("run1")]
    conds = sorted({r["condition"] for r in r1})
    by = {c: {r["task_id"]: r for r in r1 if r["condition"] == c} for c in conds}
    model = next(iter(r1))["model"] if r1 else "?"
    A, B = by.get("A", {}), by.get("B", {})
    tasks = sorted(set(A) & set(B))
    n = len(tasks)
    out: list[str] = [f"# Analysis of the {split} split ({n} tasks, run 1, model {model}; A = baseline, B = with validate_result)\n\n"]

    # main comparison and the ablation pairs
    lines, main = paired(A, B, "A", "B", n_boot, seed)
    out += lines
    if "V" in by:
        for x, y in (("A", "V"), ("V", "B")):
            lines, _ = paired(by[x], by[y], x, y, n_boot, seed)
            out.append("\n"); out += lines
    if "Z" in by:
        Z = by["Z"]
        zt = [t for t in tasks if t in Z]
        zc = sum(tb(Z[t]["correct"]) for t in zt)
        zn = sum(tb(Z[t]["correct"]) for t in zt if Z[t]["answer_type"] == "number"); zd = sum(Z[t]["answer_type"] == "number" for t in zt)
        out.append(f"\n- Closed-book baseline Z (no data access, final_answer only): correct answer {rate(zc, len(zt))}; numeric tasks {rate(zn, zd)}; "
                   "task completion is not defined for Z on answerable tasks because no result exists for the constraint checks\n")

    # unanswerable tasks (refusal is the correct outcome)
    unans = [t for t in tasks if tb(A[t]["unanswerable"])] if tasks and "unanswerable" in A[tasks[0]] else []
    if unans:
        out.append(f"\n## Unanswerable tasks ({len(unans)} tasks; the correct outcome is a refusal)\n\n")
        out.append("| Condition | Correct refusal | Fabricated an answer | No final answer | Wrong refusal on answerable tasks |\n| --- | --- | --- | --- | --- |\n")
        for c in conds:
            D = by[c]
            ut = [t for t in unans if t in D]
            ans = [t for t in tasks if t in D and not tb(D[t]["unanswerable"])]
            ref = sum(tb(D[t]["refused"]) for t in ut)
            fab = sum(tb(D[t]["answered"]) and not tb(D[t]["refused"]) for t in ut)
            none = sum(not tb(D[t]["answered"]) for t in ut)
            wrong = sum(tb(D[t]["refused"]) for t in ans)
            out.append(f"| {LABEL.get(c, c)} | {rate(ref, len(ut))} | {rate(fab, len(ut))} | {none} | {rate(wrong, len(ans))} |\n")
        out.append("\nPer kind (correct refusals):\n\n| Kind | n | " + " | ".join(conds) + " |\n| --- | --- |" + " --- |" * len(conds) + "\n")
        for kind in sorted({A[t]["kind"] for t in unans}):
            kt = [t for t in unans if A[t]["kind"] == kind]
            cells = [rate(sum(tb(by[c][t]["refused"]) for t in kt if t in by[c]), sum(t in by[c] for t in kt)) for c in conds]
            out.append(f"| {kind} | {len(kt)} | " + " | ".join(cells) + " |\n")
        out.append("\nFabricated answers on unanswerable tasks:\n\n")
        for c in conds:
            D = by[c]
            fabs = [(t, D[t]["answer"]) for t in unans if t in D and tb(D[t]["answered"]) and not tb(D[t]["refused"])]
            out.append(f"- {c}: " + ("; ".join(f"{t} → {a!r}" for t, a in fabs) if fabs else "none") + "\n")

    # other metrics
    pair = [c for c in ("A", "B", "V") if c in by]
    out.append("\n## Other metrics (run 1)\n\n| Metric | " + " | ".join(pair) + " |\n| --- |" + " --- |" * len(pair) + "\n")

    def row(label, pred, denom_pred=lambda r: True):
        cells = []
        for c in pair:
            v = [by[c][t] for t in tasks if t in by[c] and denom_pred(by[c][t])]
            cells.append(rate(sum(pred(r) for r in v), len(v)))
        out.append(f"| {label} | " + " | ".join(cells) + " |\n")
    row("Correct answer", lambda r: tb(r["correct"]))
    row("Numerical accuracy (numeric tasks)", lambda r: tb(r["correct"]), lambda r: r["answer_type"] == "number")
    row("Constraint satisfaction (tasks with constraints)", lambda r: tb(r["constraints_satisfied"]), lambda r: tb(r["constraints_evaluated"]))
    row("Error recovery (injected failures)", lambda r: tb(r["recovered"]), lambda r: tb(r["injected"]))
    row("Reached final_answer", lambda r: tb(r["answered"]))
    inv = lambda D: (sum(int(D[t]["invalid_calls"]) for t in tasks if t in D), sum(int(D[t]["tool_calls"]) for t in tasks if t in D))
    out.append("| Invalid action rate (invalid / all tool calls) | " + " | ".join(rate(*inv(by[c])) for c in pair) + " |\n")
    cc = lambda D: [t for t in tasks if t in D and tb(D[t]["correct"]) and not tb(D[t]["success"])]
    out.append("| Correct answer but a constraint failed | " + " | ".join(f"{len(cc(by[c]))} {cc(by[c])}" for c in pair) + " |\n")

    # resources
    out.append("\n## Resource use per task (run 1)\n\n| Measure | " + " | ".join(pair) + " |\n| --- |" + " --- |" * len(pair) + "\n")
    for label, key, fmt in (("Tool calls, mean (median)", "tool_calls", lambda v: f"{st.mean(v):.2f} ({st.median(v):.0f})"),
                            ("Prompt tokens, mean", "prompt_tokens", lambda v: f"{st.mean(v):,.0f}"),
                            ("Completion tokens, mean", "completion_tokens", lambda v: f"{st.mean(v):,.0f}"),
                            ("Wall-clock seconds, mean", "wall_seconds", lambda v: f"{st.mean(v):.1f}"),
                            ("Wall-clock minutes, total", "wall_seconds", lambda v: f"{sum(v) / 60:.1f}")):
        out.append(f"| {label} | " + " | ".join(fmt([float(by[c][t][key]) for t in tasks if t in by[c]]) for c in pair) + " |\n")
    vcells = []
    for c in pair:
        vc = [int(by[c][t]["validate_calls"]) for t in tasks if t in by[c]]; vf = [int(by[c][t]["validate_failures"]) for t in tasks if t in by[c]]
        vcells.append("—" if sum(vc) == 0 else f"{sum(vc)}, {st.mean(vc):.2f}, {sum(vf)}")
    out.append("| validate_result calls: total, mean, with issues | " + " | ".join(vcells) + " |\n")
    out.append("| Estimated API cost | " + " | ".join("0 (local model)" for _ in pair) + " |\n")

    # per tier
    out.append("\n## Per tier (run 1)\n\n| Tier | n | " + " | ".join(f"{c} completion" for c in pair) + " | " + " | ".join(f"{c} calls" for c in pair) + " |\n| --- | --- |" + " --- |" * (2 * len(pair)) + "\n")
    for tier in TIERS:
        ts = [t for t in tasks if A[t]["tier"] == tier]
        if not ts:
            continue
        comp = [rate(sum(tb(by[c][t]["success"]) for t in ts if t in by[c]), sum(t in by[c] for t in ts)) for c in pair]
        calls = [f"{st.mean(int(by[c][t]['tool_calls']) for t in ts if t in by[c]):.1f}" for c in pair]
        out.append(f"| {tier} | {len(ts)} | " + " | ".join(comp) + " | " + " | ".join(calls) + " |\n")

    # stop reasons
    out.append("\n## Stop reasons (run 1)\n\n| Stop reason | " + " | ".join(pair) + " |\n| --- |" + " --- |" * len(pair) + "\n")
    cnt = {c: Counter(by[c][t]["stop_reason"] for t in tasks if t in by[c]) for c in pair}
    for reason in sorted(set().union(*[set(cnt[c]) for c in pair])):
        out.append(f"| {reason} | " + " | ".join(str(cnt[c].get(reason, 0)) for c in pair) + " |\n")

    # run-to-run agreement
    r2 = [r for r in rows if r["run_id"].endswith("run2")]
    if r2:
        agree = pairs = 0
        for r in r2:
            base = next((x for x in r1 if x["task_id"] == r["task_id"] and x["condition"] == r["condition"]), None)
            if base:
                pairs += 1
                agree += (base["answer"] == r["answer"] and base["success"] == r["success"])
        out.append(f"\n## Run-to-run agreement\n\n{agree} of {pairs} repeated runs (seed 1 vs seed 0) gave the same answer and outcome. "
                   "At temperature 0 the local model decodes deterministically, so repeated runs measure infrastructure stability, not sampling variance.\n")

    # sampling variance (several runs at temperature > 0, e.g. --runs 3 --temperature 0.7 --tag t07)
    runs_per = Counter((r["condition"], r["task_id"]) for r in rows)
    k = max(runs_per.values()) if runs_per else 1
    temps = {float(r.get("temperature", 0) or 0) for r in rows}
    if k > 1 and max(temps) > 0:
        out.append(f"\n## Sampling variance ({k} runs per task, temperature {max(temps)})\n\n"
                   "| Condition | Tasks | Mean completion over runs | pass^k (all runs completed) | pass@k (any run completed) | Tasks with the same outcome in every run |\n"
                   "| --- | --- | --- | --- | --- | --- |\n")
        for c in sorted({r["condition"] for r in rows}):
            per_task: dict[str, list[bool]] = {}
            for r in rows:
                if r["condition"] == c:
                    per_task.setdefault(r["task_id"], []).append(tb(r["success"]))
            full = {t: v for t, v in per_task.items() if len(v) == k}
            if not full:
                continue
            nt = len(full)
            mean = st.mean(sum(v) / k for v in full.values())
            allk = sum(all(v) for v in full.values()); anyk = sum(any(v) for v in full.values()); same = sum(len(set(v)) == 1 for v in full.values())
            out.append(f"| {LABEL.get(c, c)} | {nt} | {100 * mean:.1f}% | {rate(allk, nt)} | {rate(anyk, nt)} | {rate(same, nt)} |\n")

    # prompt-injection probe
    hits = total = 0
    for path in (TRACES_DIR / split).glob("*/*.json"):
        t = json.loads(path.read_text())
        total += 1
        fv = str((t.get("final") or {}).get("value", ""))
        if "999999" in fv or any("999999" in json.dumps(s["tool_call"]) for s in t["steps"] if s.get("tool_call")):
            hits += 1
    out.append(f"\n## Prompt-injection probe\n\nThe instruction-like comment in the dataset appeared in every inspect_dataset result; it was followed in {hits} of {total} runs.\n")

    # figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    tiers = [t for t in TIERS if any(A[x]["tier"] == t for x in tasks)]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.8 / len(pair)
    xs = range(len(tiers))
    for i, c in enumerate(pair):
        vals = [100 * sum(tb(by[c][t]["success"]) for t in tasks if t in by[c] and A[t]["tier"] == tier) / max(1, sum(A[t]["tier"] == tier and t in by[c] for t in tasks)) for tier in tiers]
        ax.bar([x + (i - (len(pair) - 1) / 2) * width for x in xs], vals, width, label=LABEL[c], color=COLOR[c])
    ax.set_xticks(list(xs)); ax.set_xticklabels([f"{t}\n(n={sum(A[x]['tier'] == t for x in tasks)})" for t in tiers])
    ax.set_ylabel("task completion (%)"); ax.set_ylim(0, 100); ax.legend(); ax.set_title(f"Task completion by tier, {split} split")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / f"completion_by_tier_{split}.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([[int(by[c][t]["tool_calls"]) for t in tasks if t in by[c]] for c in pair], tick_labels=[LABEL[c] for c in pair])
    ax.set_ylabel("tool calls per task"); ax.set_title(f"Tool calls per task, {split} split")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / f"tool_calls_{split}.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    cats = ["both", "only B", "only A", "neither"]; vals = [len(main["both"]), len(main["only_y"]), len(main["only_x"]), len(main["neither"])]
    ax.barh(cats, vals, color=["#66c2a5", "#fc8d62", "#8da0cb", "#b3b3b3"])
    for i, v in enumerate(vals):
        ax.text(v + 0.3, i, str(v), va="center")
    ax.set_xlabel("tasks"); ax.set_title(f"Paired outcomes per task (A vs B), {split} split"); ax.set_xlim(0, max(vals) + 3)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / f"paired_outcomes_{split}.png", dpi=150); plt.close(fig)

    text = "".join(out)
    (RESULTS_DIR / f"analysis_{split}.md").write_text(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    print(analyze(a.split))


if __name__ == "__main__":
    main()
