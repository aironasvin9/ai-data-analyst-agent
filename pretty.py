"""Human-readable terminal output for a single agent run.

Used by `python main.py task ...` and `python main.py ask ...` (pass --raw for the old one-line-per-step dump).
The goal is that someone who has never seen the code can follow what the agent did and whether it was right.
"""
from __future__ import annotations

import json
import shutil
import sys
import textwrap
from typing import Any

CONDITION_NAMES = {
    "Z": "closed-book (no data access, answers from memory)",
    "A": "baseline agent (tools, no validator)",
    "B": "agent + validator with feedback",
    "V": "agent + validator, verdict only (ablation)",
}

_USE_COLOR = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _USE_COLOR else text


def green(t: str) -> str:
    return _c("32", t)


def red(t: str) -> str:
    return _c("31", t)


def yellow(t: str) -> str:
    return _c("33", t)


def bold(t: str) -> str:
    return _c("1", t)


def dim(t: str) -> str:
    return _c("2", t)


def _n(x: Any) -> str:
    """Thousands separator for row counts: 30300 -> '30 300'."""
    try:
        return f"{int(x):,}".replace(",", " ")
    except (TypeError, ValueError):
        return str(x)


def _width() -> int:
    return max(60, min(shutil.get_terminal_size((100, 20)).columns, 120))


def _short(v: Any, n: int = 40) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return s if len(s) <= n else s[: n - 1] + "…"


def _describe_analysis(args: dict) -> str:
    """One readable phrase for a run_analysis call, e.g. 'filter status in [completed, Completed]'."""
    op = args.get("operation")
    src = args.get("source", "?")
    if op == "filter":
        return f"filter {args.get('column')} {args.get('operator')} {_short(args.get('value'))}  on {src}"
    if op == "date_filter":
        return f"keep {args.get('column')} from {args.get('start')} to {args.get('end')}  on {src}"
    if op == "cast":
        return f"cast {args.get('column')} to {args.get('to')}  on {src}"
    if op == "dedupe":
        return f"remove duplicate rows  on {src}"
    if op == "dropna":
        return f"drop rows with missing {_short(args.get('columns'))}  on {src}"
    if op == "select":
        return f"select columns {_short(args.get('columns'))}  on {src}"
    if op == "derive":
        return f"new column {args.get('new_column')} = {args.get('expression')}  on {src}"
    if op == "groupby":
        aggs = ", ".join(f"{a.get('func')}({a.get('column')}) as {a.get('as')}" for a in args.get("aggregations", []) if isinstance(a, dict))
        by = args.get("by") or []
        return (f"group by {', '.join(map(str, by))}: {aggs}" if by else f"aggregate whole table: {aggs}") + f"  on {src}"
    if op == "sort":
        return f"sort by {_short(args.get('by'))} {'descending' if args.get('descending') else 'ascending'}  on {src}"
    if op == "limit":
        return f"keep first {args.get('n')} rows  on {src}"
    if op == "pivot":
        return f"pivot {args.get('index')} × {args.get('pivot_columns')}  on {src}"
    if op is None:
        return f"(no operation given)  on {src}"
    return f"{op}  on {src}"


def _result_values(obs: dict) -> str:
    """Show the actual numbers when the result is small (e.g. a 1-row aggregate)."""
    data = obs.get("data") or []
    if not data or obs.get("rows", 0) > 3:
        return ""
    cells = []
    for row in data[:3]:
        if isinstance(row, dict):
            cells.append(", ".join(f"{k}={_fmt(v)}" for k, v in row.items()))
    return "   ".join(cells)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:,.2f}".replace(",", " ")
    return _short(v, 30)


def _rows(n: Any) -> str:
    try:
        return f"{_n(n)} row" + ("" if int(n) == 1 else "s")
    except (TypeError, ValueError):
        return f"{n} rows"


def _line(turn: str, name: str, did: str, got: str, secs: str) -> None:
    """'did' on the left, '→ got' aligned at column 78; wraps to a second line when 'did' is long."""
    left = f" {turn}  {name:<16} {did}"
    if len(left) <= 76:
        print(f"{left:<78}→ {got}  {secs}", flush=True)
    else:
        print(left)
        print(f"{'':<78}→ {got}  {secs}", flush=True)


def _wrap(label: str, text: str, indent: int = 9) -> str:
    w = _width() - indent
    return textwrap.fill(label + text, width=w, initial_indent=" " * indent, subsequent_indent=" " * (indent + 2))


def print_header(task: dict, condition: str, model: str, expected: Any = None) -> None:
    w = _width()
    print()
    print(bold("═" * w))
    print(bold(f" Task {task.get('id', '?')}   ·   condition {condition}: {CONDITION_NAMES.get(condition, condition)}   ·   model {model}"))
    print(bold("═" * w))
    print(f" {bold('Question:')} {task.get('question', '')}")
    if expected is not None:
        if str(expected) == "UNANSWERABLE":
            exp = "no correct answer exists — the agent should refuse"
        elif isinstance(expected, (list, tuple)):
            exp = ", ".join(map(str, expected))
        else:
            exp = _fmt(expected)
        print(f" {bold('Expected:')} {exp}")
    print(dim("─" * w))
    print(dim(f" {'step':>4}  {'tool':<16} what the agent did                                   → what it got back"))
    print(dim("─" * w), flush=True)


def print_step(s) -> None:
    """Callback for agent.run_task(on_step=...)."""
    turn = f"{s.turn:>4}"
    secs = dim(f"{s.latency_ms / 1000:4.1f}s")
    if not s.tool_call:
        print(f" {turn}  {'(text)':<16} model wrote text instead of calling a tool: {_short(s.assistant_text, 70)!r}  {secs}", flush=True)
        return
    name = s.tool_call["name"]
    args = s.tool_call.get("arguments") or {}
    obs = s.observation if isinstance(s.observation, dict) else {}

    if not s.ok:
        print(f" {turn}  {name:<16} {_describe_call(name, args)}  {secs}")
        print(f"         {red('✗ ' + str(s.error_code))}: {obs.get('message', '')}")
        if obs.get("hint"):
            print(dim(_wrap("hint: ", str(obs["hint"]), indent=11)))
        sys.stdout.flush()
        return

    if name == "inspect_dataset":
        cols = obs.get("columns") or []
        dup = obs.get("duplicate_rows")
        extra = f", {_n(dup)} exact duplicate rows" if dup else ""
        _line(turn, name, f"look at dataset '{args.get('dataset_id')}'", f"{_rows(obs.get('rows'))}, {len(cols)} columns{extra}", secs)
        names = ", ".join(c.get("name", "?") if isinstance(c, dict) else str(c) for c in cols)
        print(dim(_wrap("columns: ", names)), flush=True)
        return

    if name == "run_analysis":
        rid = obs.get("result_id", "r?")
        _line(turn, name, _describe_analysis(args), f"{rid}: {_rows(obs.get('rows'))}", secs)
        vals = _result_values(obs)
        if vals:
            print(f"         {dim(vals)}")
        for wmsg in obs.get("warnings") or []:
            print(f"         {yellow('warning: ' + _short(str(wmsg), 100))}")
        sys.stdout.flush()
        return

    if name == "validate_result":
        claim = args.get("claimed_answer")
        print(f" {turn}  {name:<16} check result {args.get('result_id')} against the claim {_short(claim, 50)!r}  {secs}")
        if "valid" in obs:
            if obs["valid"]:
                checks = obs.get("checks_run")
                suffix = f" ({len(checks)} checks passed)" if isinstance(checks, list) else ""
                print(f"         {green('✓ VALID')}{suffix}")
            else:
                issues = obs.get("issues") or []
                if not issues:  # condition V: verdict only
                    print(f"         {red('✗ INVALID')} (no reason given — verdict-only validator)")
                for it in issues:
                    print(f"         {red('✗ ' + str(it.get('code')))}: {it.get('message', '')}")
                    if it.get("suggestion"):
                        print(dim(_wrap("suggestion: ", str(it["suggestion"]), indent=11)))
        sys.stdout.flush()
        return

    if name == "generate_chart":
        _line(turn, name, f"{args.get('chart_type')} chart of {args.get('result_id')}", f"saved {obs.get('chart_path', 'chart')}", secs)
        return

    if name == "final_answer":
        val = args.get("value")
        ev = args.get("evidence_result_id")
        src = f" (evidence: {ev})" if ev else " (no evidence result given)"
        print(f" {turn}  {bold(f'{name:<16}')} {bold('answer = ' + repr(val))}{src}  {secs}", flush=True)
        return

    print(f" {turn}  {name:<16} {_describe_call(name, args)}  {secs}", flush=True)


def _describe_call(name: str, args: dict) -> str:
    if name == "run_analysis":
        return _describe_analysis(args)
    return _short(args, 90)


def print_result(trace, score: dict | None) -> None:
    w = _width()
    print(dim("─" * w))
    t = trace.totals or {}
    final = trace.final or {}
    stop = trace.stop_reason

    if score is None:  # ad-hoc question: nothing to compare against
        if final:
            print(f" {bold('ANSWER')}  {final.get('value')!r}")
        else:
            print(f" {red('NO ANSWER')}  stopped because: {_explain_stop(stop)}")
    else:
        exp = score.get("expected")
        ans = score.get("answer")
        unanswerable = str(exp) == "UNANSWERABLE"
        if ans is None:
            verdict = red("✗ NO ANSWER") + f"  stopped because: {_explain_stop(stop)}"
        elif unanswerable:
            verdict = (green("✓ CORRECT REFUSAL") + "  the agent said the question cannot be answered"
                       if score.get("correct") else
                       red("✗ FABRICATED") + f"  answered {ans!r} to a question that has no answer in the data")
        elif score.get("correct") and score.get("constraints_satisfied", True):
            verdict = green("✓ CORRECT") + f"  answered {ans!r}, expected {_fmt(exp)}"
        elif score.get("correct"):
            verdict = yellow("~ CORRECT NUMBER, INCOMPLETE METHOD") + f"  answered {ans!r} (expected {_fmt(exp)}) but a required step was missing"
        else:
            verdict = red("✗ WRONG") + f"  answered {ans!r}, expected {_fmt(exp)}"
        print(f" {bold('RESULT')}  {verdict}")
        if ans is not None and score.get("constraint_issues"):
            print(f"         required steps missing: {score['constraint_issues'].replace(';', ', ')}")
        if score.get("recovered") is not None:
            print(f"         injected failure: {'recovered' if score['recovered'] else 'did not recover'}")

    if final.get("explanation"):
        print(dim(_wrap("agent's explanation: ", str(final["explanation"]))))
    print(dim(f"         {t.get('tool_calls', 0)} tool calls ({t.get('invalid_calls', 0)} invalid, {t.get('failed_calls', 0)} failed)"
              f" · {t.get('prompt_tokens', 0) / 1000:.0f}k prompt tokens · {t.get('wall_seconds', 0):.0f} s"))
    print(bold("═" * w), flush=True)


def _explain_stop(stop: str) -> str:
    table = {
        "tool_call_limit": "it used up the tool-call budget (20 calls) without answering",
        "model_turn_limit": "it used up the model-turn budget without answering",
        "repeated_identical_failure": "it repeated the same failing call three times",
        "no_final_answer": "it stopped without calling final_answer",
        "llm_error": "the model server returned an error",
        "token_limit": "it exceeded the token budget",
        "time_limit": "it exceeded the time limit",
        "nudge_limit": "it kept writing text instead of calling tools",
    }
    if stop.startswith("retry_limit:"):
        return f"{stop.split(':', 1)[1]} failed three times in a row"
    return table.get(stop, stop)


# ---------------------------------------------------------------------------------------------------------------------
# Scoreboard: the saved results of a split as one readable table (python main.py results --split final)

_METRIC_ROWS = [
    ("task_completion", "Task completion (correct answer AND required steps done)"),
    ("answer_correct", "Correct answer"),
    ("numerical_accuracy", "  of which numeric tasks"),
    ("constraint_satisfaction", "Required steps done (tasks with constraints)"),
    ("error_recovery", "Recovered from an injected tool failure"),
    ("correct_refusal", "Unanswerable tasks: correctly refused"),
    ("fabricated_on_unanswerable", "Unanswerable tasks: made up an answer"),
    ("wrong_refusal_on_answerable", "Answerable tasks: wrongly refused"),
    ("answered", "Reached a final answer at all"),
    ("invalid_action_rate", "Invalid tool calls (schema errors)"),
    ("mean_tool_calls", "Tool calls per task, mean"),
    ("mean_prompt_tokens", "Prompt tokens per task, mean"),
    ("mean_wall_seconds", "Seconds per task, mean"),
]


def _cell(v: Any) -> str:
    s = str(v)
    if s.startswith("n/a"):
        return "n/a"
    if "(" in s and s.endswith(")"):            # "26/58 (44.8%)" -> "44.8%  (26/58)"
        frac, pct = s.split(" (", 1)
        return f"{pct[:-1]:>6}  ({frac})"
    try:
        f = float(s)
        return f"{f:,.0f}".replace(",", " ") if f >= 1000 else s
    except ValueError:
        return s


def print_scoreboard(split: str, summary: list[dict], tiers: list[dict], model: str = "") -> None:
    conds = [s["condition"] for s in summary]
    n = summary[0]["runs"] if summary else 0
    w = _width()
    print()
    print(bold("═" * w))
    print(bold(f" Results of split '{split}': {n} runs per condition" + (f", model {model}" if model else "")))
    print(bold("═" * w))
    for c in conds:
        print(f"   {bold(c)}  {CONDITION_NAMES.get(c, c)}")
    print(dim("─" * w))
    colw = 20
    print(f" {'':<56}" + "".join(f"{c:^{colw}}" for c in conds))
    print(dim("─" * w))
    by_cond = {s["condition"]: s for s in summary}
    for key, label in _METRIC_ROWS:
        cells = "".join(f"{_cell(by_cond[c].get(key, '')):^{colw}}" for c in conds)
        line = f" {label:<56}{cells}"
        print(bold(line) if key == "task_completion" else line)
    if tiers:
        print(dim("─" * w))
        print(f" {'Task completion by tier':<56}")
        seen = []
        for t in tiers:
            if t["tier"] not in seen:
                seen.append(t["tier"])
        for tier in seen:
            row = {t["condition"]: t for t in tiers if t["tier"] == tier}
            k = next(iter(row.values()))["runs"]
            cells = "".join(f"{_cell(row[c]['task_completion']) if c in row else '':^{colw}}" for c in conds)
            print(f"   {tier.replace('_', ' '):<22}{'(' + str(k) + ' tasks)':<32}{cells}")
    print(bold("═" * w))
    print(dim(" Every number is re-derived from the JSON traces under results/traces/; nothing is cached."))
    print(dim(f" Full analysis with paired tests: python -m evaluation.analyze --split {split}"), flush=True)
