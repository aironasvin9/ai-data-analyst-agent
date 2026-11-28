"""Command-line entry point.

  python main.py check                         # can we reach the model? does tool calling work?
  python main.py ask "Which country ..."       # run the agent on one ad-hoc question (condition A or --condition B)
  python main.py task dev-004 --condition B    # run one evaluation task and print the trace summary
  python main.py reference dev-004             # print the reference answer of a task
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
    from agent import run_task
    from llm import make_llm

    task = {"id": "adhoc", "dataset": a.dataset, "question": a.question, "constraints": {}, "injection": None}
    trace = run_task(task, a.condition, make_llm(), run_id=f"adhoc-{int(time.time())}", on_step=_print_step)
    _print_summary(trace)
    out = TRACES_DIR / "adhoc" / f"{trace.run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(trace.to_json())
    print("trace:", out)


def cmd_task(a) -> None:
    from agent import run_task
    from evaluation.evaluate import load_tasks, score_trace
    from llm import make_llm

    split = a.task_id.split("-")[0]
    task = next(t for t in load_tasks(split) if t["id"] == a.task_id)
    print("Question:", task["question"])
    trace = run_task(task, a.condition, make_llm(), run_id=f"single-{a.condition}-{a.task_id}", on_step=_print_step)
    _print_summary(trace)
    row = score_trace(task, json.loads(trace.to_json()))
    print("score:", {k: row[k] for k in ("expected", "answer", "correct", "constraints_satisfied", "success", "recovered")})


def cmd_reference(a) -> None:
    from evaluation.evaluate import load_tasks
    from evaluation.reference_solutions import solve

    split = a.task_id.split("-")[0]
    task = next(t for t in load_tasks(split) if t["id"] == a.task_id)
    print(task["question"])
    print("reference answer:", solve(task))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    p = sub.add_parser("ask")
    p.add_argument("question")
    p.add_argument("--dataset", default="sales")
    p.add_argument("--condition", choices=["Z", "A", "B"], default="A")
    p.set_defaults(fn=cmd_ask)
    p = sub.add_parser("task")
    p.add_argument("task_id")
    p.add_argument("--condition", choices=["Z", "A", "B"], default="A")
    p.set_defaults(fn=cmd_task)
    p = sub.add_parser("reference")
    p.add_argument("task_id")
    p.set_defaults(fn=cmd_reference)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
