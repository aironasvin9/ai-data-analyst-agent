"""Command-line entry point.

  python main.py check                         # can we reach the model? does tool calling work?
  python main.py ask "Which country ..."       # run the agent on one ad-hoc question (--condition Z|A|B|V, default A)
  python main.py task dev-004 --condition B    # run one evaluation task; readable step-by-step output (--raw for the compact dump)
  python main.py reference dev-004             # print the reference answer of a task
  python main.py results --split final         # readable scoreboard of a finished split, re-derived from the saved traces
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from config import TRACES_DIR, settings


def cmd_check(_a) -> None:
    from llm import LLMError, make_llm

    llm = make_llm()
    print(f"model={llm.model} base_url={llm.base_url} api_style={settings.llm_api_style} num_ctx={getattr(llm, 'num_ctx', 'n/a')}")
    tools = [{"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression",
                                               "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}]
    try:
        r = llm.chat([{"role": "user", "content": "What is 17 * 23? Use the calculator tool."}], tools)
    except LLMError as e:
        print("FAILED:", e)
        sys.exit(1)
    if r.tool_calls:
        print(f"OK: tool call {r.tool_calls[0].name}({r.tool_calls[0].arguments}) in {r.latency_ms} ms; "
              f"tokens {r.prompt_tokens}+{r.completion_tokens}")
    else:
        print("WARNING: the model answered in text without calling the tool:", r.content[:200])


def _print_step(s) -> None:
    if s.tool_call:
        args = json.dumps(s.tool_call["arguments"], ensure_ascii=False)
        flag = "ok " if s.ok else f"ERR:{s.error_code}"
        print(f"  [{s.turn}] {s.tool_call['name']}({args[:160]}) -> {flag}  ({s.latency_ms / 1000:.1f}s)", flush=True)
        if isinstance(s.observation, dict):
            if s.observation.get("rows") is not None:
                print(f"       rows={s.observation['rows']} cols={s.observation.get('columns')}", flush=True)
            if s.observation.get("error"):
                print(f"       {s.observation.get('message')} {s.observation.get('hint', '')}", flush=True)
            if "valid" in s.observation and s.tool_call["name"] == "validate_result":
                codes = [i["code"] for i in s.observation.get("issues", [])]
                print(f"       validator: {'VALID' if s.observation['valid'] else 'issues ' + str(codes)}", flush=True)
    else:
        print(f"  [{s.turn}] text: {s.assistant_text[:200]!r}", flush=True)


def _print_summary(trace) -> None:
    print(f"stop={trace.stop_reason} final={trace.final} totals={trace.totals}")


def cmd_ask(a) -> None:
    import pretty
    from agent import run_task
    from llm import make_llm

    llm = make_llm()
    task = {"id": "adhoc", "dataset": a.dataset, "question": a.question, "constraints": {}, "injection": None}
    if a.raw:
        trace = run_task(task, a.condition, llm, run_id=f"adhoc-{int(time.time())}", on_step=_print_step)
        _print_summary(trace)
    else:
        pretty.print_header(task, a.condition, llm.model)
        trace = run_task(task, a.condition, llm, run_id=f"adhoc-{int(time.time())}", on_step=pretty.print_step)
        pretty.print_result(trace, None)
    out = TRACES_DIR / "adhoc" / f"{trace.run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(trace.to_json())
    print("trace:", out)


def cmd_task(a) -> None:
    from agent import run_task
    from evaluation.evaluate import find_task, score_trace
    from llm import make_llm

    import pretty
    from evaluation.reference_solutions import solve

    task = find_task(a.task_id)
    llm = make_llm()
    if a.raw:
        print("Question:", task["question"])
        trace = run_task(task, a.condition, llm, run_id=f"single-{a.condition}-{a.task_id}", on_step=_print_step)
        _print_summary(trace)
        row = score_trace(task, json.loads(trace.to_json()))
        print("score:", {k: row[k] for k in ("expected", "answer", "correct", "constraints_satisfied", "success", "recovered")})
        return
    pretty.print_header(task, a.condition, llm.model, expected=solve(task))
    trace = run_task(task, a.condition, llm, run_id=f"single-{a.condition}-{a.task_id}", on_step=pretty.print_step)
    row = score_trace(task, json.loads(trace.to_json()))
    pretty.print_result(trace, row)


def cmd_reference(a) -> None:
    from evaluation.evaluate import find_task
    from evaluation.reference_solutions import solve

    task = find_task(a.task_id)
    print(task["question"])
    print("reference answer:", solve(task))


def cmd_results(a) -> None:
    import pretty
    from evaluation.evaluate import by_tier, rescore, summarise

    rows = rescore(a.split)
    if not rows:
        print(f"no traces found for split '{a.split}' under {TRACES_DIR}")
        sys.exit(1)
    models = sorted({r.get("model", "") for r in rows if r.get("model")})
    pretty.print_scoreboard(a.split, summarise(rows), by_tier(rows), model=", ".join(models))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    p = sub.add_parser("ask")
    p.add_argument("question")
    p.add_argument("--dataset", default="sales")
    p.add_argument("--condition", choices=["Z", "A", "B", "V"], default="A")
    p.add_argument("--raw", action="store_true", help="compact one-line-per-step output instead of the readable view")
    p.set_defaults(fn=cmd_ask)
    p = sub.add_parser("task")
    p.add_argument("task_id")
    p.add_argument("--condition", choices=["Z", "A", "B", "V"], default="A")
    p.add_argument("--raw", action="store_true", help="compact one-line-per-step output instead of the readable view")
    p.set_defaults(fn=cmd_task)
    p = sub.add_parser("reference")
    p.add_argument("task_id")
    p.set_defaults(fn=cmd_reference)
    p = sub.add_parser("results")
    p.add_argument("--split", default="final", help="final, final-14b, final-t07, test, dev")
    p.set_defaults(fn=cmd_results)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
