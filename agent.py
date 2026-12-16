"""The action-observation loop: model proposes one tool call, Python validates and executes it, the
observation goes back, until final_answer or a limit. One JSON trace per run."""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from config import settings
from evaluation.error_injection import Injector
from llm import LLMError, Reply, ToolCall
from prompts import PROMPT_VERSION, system_prompt, user_prompt
from tools.common import ToolError
from tools.registry import Toolbox


@dataclass
class Limits:
    max_tool_calls: int = settings.max_tool_calls
    max_model_turns: int = settings.max_model_turns
    max_retries: int = settings.max_retries          # consecutive failures of the same tool
    max_total_tokens: int = settings.max_total_tokens
    max_seconds: float = settings.max_seconds
    max_identical_failures: int = 3                  # the same failing call (name + args) this many times -> stop
    max_nudges: int = 2                              # text replies without a tool call that get a "call a tool" reminder
    parse_text_final_answer: bool = True             # harness v2: a reply that WRITES final_answer(...) as text is parsed as the call


@dataclass
class Step:
    turn: int
    assistant_text: str
    tool_call: dict | None
    ok: bool
    error_code: str | None
    observation: Any
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int


@dataclass
class Trace:
    run_id: str
    task_id: str
    condition: str
    model: str
    prompt_version: str
    seed: int
    started_at: str
    limits: dict
    steps: list[Step] = field(default_factory=list)
    temperature: float = 0.0
    stop_reason: str = ""
    final: dict | None = None
    final_text: str = ""
    injection_events: list[dict] = field(default_factory=list)
    evaluation_checks: dict = field(default_factory=dict)  # evaluator-side lineage checks; never shown to the model
    totals: dict = field(default_factory=dict)
    error: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, ensure_ascii=False, default=str)


def _obs_text(obs: Any) -> str:
    text = json.dumps(obs, ensure_ascii=False, default=str)
    if len(text) > 6000:  # keep the context small for local models
        text = text[:6000] + ' ... [truncated]"}'
    return text


CONSTRAINT_CODES = {"DATE_RANGE_NOT_APPLIED", "DATE_RANGE_UNVERIFIABLE", "STATUS_FILTER_MISSING", "STATUS_UNVERIFIABLE",
                    "STATUS_EXCLUSION_MISSING", "DUPLICATES_NOT_REMOVED", "INVALID_PRICES_NOT_EXCLUDED", "PRICE_UNVERIFIABLE",
                    "GROUP_COLUMN_MISSING", "MIN_ORDER_COUNT_VIOLATION", "METRIC_MISMATCH"}


def evaluation_checks(box: Toolbox) -> dict:
    """Run the deterministic lineage checks on the evidence result (or the last result) for scoring."""
    from tools.validate import validate_result

    constraints = box.task.get("constraints") or {}
    rid = (box.final or {}).get("evidence_result_id")
    ids = box.store.ids()
    if rid not in ids:
        rid = ids[-1] if ids else None
    if rid is None:
        return {"result_id": None, "constraint_issues": sorted(CONSTRAINT_CODES & set()) , "constraints_satisfied": not constraints, "evaluated": False}
    try:
        out = validate_result(box.store, rid, (box.final or {}).get("value"), constraints)
    except ToolError as e:
        return {"result_id": rid, "constraint_issues": [e.code], "constraints_satisfied": False, "evaluated": False}
    issues = [i["code"] for i in out["issues"]]
    cons = sorted(set(issues) & CONSTRAINT_CODES)
    return {"result_id": rid, "constraint_issues": cons, "all_issues": issues, "constraints_satisfied": not cons, "evaluated": True}


_TEXT_FINAL = re.compile(r"final_answer\s*\((.*)\)\s*$", re.DOTALL)
_KV = re.compile(r"""(value|explanation|evidence_result_id)\s*=\s*("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')""", re.DOTALL)


def parse_text_final_answer(text: str) -> dict | None:
    """If a text reply is exactly a written-out final_answer(value=..., explanation=..., evidence_result_id=...) call,
    return its arguments; otherwise None. Only `final_answer` is parsed: other tools need validated JSON arguments."""
    m = _TEXT_FINAL.search(text.strip())
    if not m:
        return None
    args = {k: q[1:-1] for k, q in _KV.findall(m.group(1))}
    return args if "value" in args else None


def _fingerprint(name: str, args: Any) -> str:
    return hashlib.sha1(f"{name}:{json.dumps(args, sort_keys=True, default=str)}".encode()).hexdigest()


def run_task(task: dict, condition: str, llm, run_id: str, limits: Limits | None = None, seed: int = 0,
             on_step=None) -> Trace:
    limits = limits or Limits()
    injector = Injector(task.get("injection"))
    box = Toolbox(task, condition, run_id, injector)
    trace = Trace(run_id=run_id, task_id=task["id"], condition=condition, model=llm.name, prompt_version=PROMPT_VERSION,
                  seed=seed, temperature=float(getattr(llm, "temperature", 0.0)), started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                  limits=asdict(limits))
    text_final_answers = 0
    messages = [{"role": "system", "content": system_prompt(condition)}, {"role": "user", "content": user_prompt(task)}]
    tools = box.definitions()
    t0 = time.perf_counter()
    tokens = 0
    consecutive_fail: dict[str, int] = {}
    failing_fingerprints: dict[str, int] = {}
    stop = ""

    for turn in range(1, limits.max_model_turns + 1):
        if time.perf_counter() - t0 > limits.max_seconds:
            stop = "time_limit"
            break
        try:
            reply: Reply = llm.chat(messages, tools)
        except LLMError as e:
            trace.error = str(e)
            stop = "llm_error"
            break
        tokens += reply.prompt_tokens + reply.completion_tokens
        if not reply.tool_calls and limits.parse_text_final_answer:
            parsed = parse_text_final_answer(reply.content)
            if parsed:  # the model wrote the call as text (seen in the mid-term, B test-023); treat it as the call it meant
                reply.tool_calls = [ToolCall(id=f"text-{turn}", name="final_answer", arguments=parsed)]
                text_final_answers += 1
        if not reply.tool_calls:
            diag = None if reply.content.strip() else {"empty_reply_raw_message": reply.raw_message}
            trace.steps.append(Step(turn, reply.content, None, True, None, diag, reply.latency_ms, reply.prompt_tokens, reply.completion_tokens))
            trace.final_text = reply.content
            if on_step:
                on_step(trace.steps[-1])
            if box.done:
                stop = "final_answer"
            else:
                # nudges: text without a tool call is not an action; ask for a tool call (at most twice per run)
                nudges = sum(1 for m in messages if m.get("role") == "user" and m["content"].startswith("Do not describe"))
                if nudges < limits.max_nudges:
                    messages.append({"role": "assistant", "content": reply.content[:2000]})
                    messages.append({"role": "user", "content": "Do not describe the steps and do not send an empty reply. Call the next tool now "
                                                                 "(run_analysis for the next operation, or final_answer with the value if you already have it)."})
                    continue
                stop = "no_final_answer"
            break
        call = reply.tool_calls[0]
        extra = len(reply.tool_calls) - 1
        args_for_msg = call.arguments if isinstance(call.arguments, str) else json.dumps(call.arguments, ensure_ascii=False)
        messages.append({"role": "assistant", "content": reply.content or "",
                         "tool_calls": [{"id": call.id, "type": "function", "function": {"name": call.name, "arguments": args_for_msg}}]})
        ok, code = True, None
        try:
            obs = box.call(call.name, call.arguments)
            consecutive_fail[call.name] = 0
        except ToolError as e:
            obs, ok, code = e.to_dict(), False, e.code
            consecutive_fail[call.name] = consecutive_fail.get(call.name, 0) + 1
            fp = _fingerprint(call.name, call.arguments)
            failing_fingerprints[fp] = failing_fingerprints.get(fp, 0) + 1
        if extra:
            obs = {**obs, "note": f"{extra} extra tool call(s) in the same reply were ignored; make one call per turn."}
        # the question is repeated after every observation so it does not fade behind long tool outputs (both conditions)
        messages.append({"role": "tool", "tool_call_id": call.id,
                         "content": _obs_text(obs) + f"\n[Reminder of the question: {task['question']}]"})
        trace.steps.append(Step(turn, reply.content, {"name": call.name, "arguments": call.arguments}, ok, code, obs,
                                reply.latency_ms, reply.prompt_tokens, reply.completion_tokens))
        if on_step:
            on_step(trace.steps[-1])
        if box.done:
            stop = "final_answer"
            break
        if not ok and failing_fingerprints.get(_fingerprint(call.name, call.arguments), 0) >= limits.max_identical_failures:
            stop = "repeated_identical_failure"
            break
        if consecutive_fail.get(call.name, 0) > limits.max_retries:
            stop = f"retry_limit:{call.name}"
            break
        if box.calls >= limits.max_tool_calls:
            stop = "tool_call_limit"
            break
        if tokens >= limits.max_total_tokens:
            stop = "token_limit"
            break
    else:
        stop = "model_turn_limit"

    trace.stop_reason = stop
    trace.final = box.final
    trace.injection_events = injector.events
    trace.evaluation_checks = evaluation_checks(box)
    pt = sum(s.prompt_tokens for s in trace.steps)
    ct = sum(s.completion_tokens for s in trace.steps)
    trace.totals = {"model_turns": len(trace.steps), "tool_calls": box.calls, "invalid_calls": box.invalid_calls,
                    "text_final_answers": text_final_answers,
                    "failed_calls": sum(1 for s in trace.steps if s.tool_call and not s.ok),
                    "prompt_tokens": pt, "completion_tokens": ct,
                    "estimated_cost_eur": round((pt * settings.cost_per_m_input + ct * settings.cost_per_m_output) / 1e6, 6),
                    "wall_seconds": round(time.perf_counter() - t0, 2),
                    "result_ids": box.store.ids()}
    return trace
