"""LLM adapters: an OpenAI-compatible chat-completions client (works with Ollama, OpenAI, OpenRouter, ...)
and a scripted mock used ONLY for tests and smoke runs. Mock results are never evaluation results."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

from config import settings


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Any  # dict after parsing; may be a string if the model emitted invalid JSON


@dataclass
class Reply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    raw_message: dict = field(default_factory=dict)


class LLMError(Exception):
    pass


class OpenAICompatibleLLM:
    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None,
                 temperature: float | None = None, seed: int | None = None, timeout: float | None = None):
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.model = model or settings.llm_model
        self.api_key = api_key or settings.llm_api_key
        self.temperature = settings.temperature if temperature is None else temperature
        self.seed = settings.seed if seed is None else seed
        self.timeout = timeout or settings.request_timeout

    @property
    def name(self) -> str:
        return self.model

    def chat(self, messages: list[dict], tools: list[dict]) -> Reply:
        body = {"model": self.model, "messages": messages, "tools": tools, "temperature": self.temperature,
                "seed": self.seed, "stream": False}
        if "11434" in self.base_url or "ollama" in self.base_url.lower():
            body["think"] = False  # Ollama: disable Qwen3 reasoning mode (ignored by servers that lack it)
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        t0 = time.perf_counter()
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read().decode())
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    last_err = LLMError(f"HTTP {e.code}: {detail}")
                    continue
                raise LLMError(f"HTTP {e.code} from {self.base_url}: {detail}") from None
            except urllib.error.URLError as e:
                raise LLMError(f"Cannot reach {self.base_url}: {e.reason}. Is Ollama running (`ollama serve`)?") from None
            except (TimeoutError, OSError) as e:
                raise LLMError(f"No reply from {self.base_url} within {self.timeout:.0f}s ({e}). "
                               "Is another model loaded? Try `ollama ps` / `ollama stop <model>`.") from None
        else:
            raise LLMError(str(last_err))
        latency = int((time.perf_counter() - t0) * 1000)
        msg = data["choices"][0]["message"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    pass  # leave as string; validation rejects it with a clear message
            calls.append(ToolCall(id=tc.get("id") or f"call_{len(calls)}", name=fn.get("name", ""), arguments=args))
        usage = data.get("usage") or {}
        return Reply(content=msg.get("content") or "", tool_calls=calls, prompt_tokens=usage.get("prompt_tokens", 0),
                     completion_tokens=usage.get("completion_tokens", 0), latency_ms=latency, raw_message=msg)


class OllamaNativeLLM:
    """Ollama's native /api/chat: same messages and tools, plus options such as the context window (num_ctx)
    and think=false. Use this for local models; the OpenAI-compatible endpoint cannot set num_ctx."""

    def __init__(self, base_url: str | None = None, model: str | None = None, temperature: float | None = None,
                 seed: int | None = None, timeout: float | None = None, num_ctx: int | None = None):
        base = (base_url or settings.llm_base_url).rstrip("/")
        self.base_url = base[:-3] if base.endswith("/v1") else base
        self.model = model or settings.llm_model
        self.temperature = settings.temperature if temperature is None else temperature
        self.seed = settings.seed if seed is None else seed
        self.timeout = timeout or settings.request_timeout
        self.num_ctx = num_ctx or settings.num_ctx

    @property
    def name(self) -> str:
        return self.model

    def chat(self, messages: list[dict], tools: list[dict]) -> Reply:
        msgs = []
        for m in messages:
            mm = {"role": m["role"], "content": m.get("content", "")}
            if m.get("tool_calls"):
                mm["tool_calls"] = [{"function": {"name": tc["function"]["name"],
                                                  "arguments": json.loads(tc["function"]["arguments"]) if isinstance(tc["function"]["arguments"], str) else tc["function"]["arguments"]}}
                                    for tc in m["tool_calls"]]
            msgs.append(mm)
        body = {"model": self.model, "messages": msgs, "tools": tools, "stream": False, "think": False,
                "options": {"temperature": self.temperature, "seed": self.seed, "num_ctx": self.num_ctx}}
        req = urllib.request.Request(f"{self.base_url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raise LLMError(f"HTTP {e.code} from {self.base_url}: {e.read().decode(errors='replace')[:500]}") from None
        except urllib.error.URLError as e:
            raise LLMError(f"Cannot reach {self.base_url}: {e.reason}. Is Ollama running?") from None
        except (TimeoutError, OSError) as e:
            raise LLMError(f"No reply from {self.base_url} within {self.timeout:.0f}s ({e}).") from None
        latency = int((time.perf_counter() - t0) * 1000)
        msg = data.get("message", {})
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    pass
            calls.append(ToolCall(id=f"call_{i}", name=fn.get("name", ""), arguments=args))
        return Reply(content=msg.get("content") or "", tool_calls=calls, prompt_tokens=data.get("prompt_eval_count", 0) or 0,
                     completion_tokens=data.get("eval_count", 0) or 0, latency_ms=latency, raw_message=msg)


def make_llm(model: str | None = None, seed: int | None = None, temperature: float | None = None):
    """The configured model client: native Ollama by default, OpenAI-compatible when LLM_API_STYLE=openai."""
    if settings.llm_api_style.lower() == "openai":
        return OpenAICompatibleLLM(model=model, seed=seed, temperature=temperature)
    return OllamaNativeLLM(model=model, seed=seed, temperature=temperature)


class MockLLM:
    """Replays a fixed list of tool calls, optionally reacting to the last observation through a callback.

    `script` is a list of (tool_name, arguments) tuples; after the script is exhausted the mock returns a
    plain text message. `react(last_observation, step_index) -> (name, args) | None` can override a step.
    """

    name = "mock"

    def __init__(self, script: list[tuple[str, dict]], react: Callable[[dict | None, int], tuple[str, dict] | None] | None = None):
        self.script = list(script)
        self.react = react
        self.i = 0
        self.text_after_script = "I have finished."  # tests can set this to a written-out final_answer(...) call

    def chat(self, messages: list[dict], tools: list[dict]) -> Reply:
        last_obs = None
        for m in reversed(messages):
            if m.get("role") == "tool":
                try:
                    last_obs = json.loads(m["content"].split("\n[Reminder of the question:")[0])
                except json.JSONDecodeError:
                    last_obs = None
                break
            if m.get("role") == "assistant":
                break
        step = None
        if self.react:
            step = self.react(last_obs, self.i)
        if step is None and self.i < len(self.script):
            step = self.script[self.i]
        self.i += 1
        if step is None:
            return Reply(content=self.text_after_script, tool_calls=[])
        name, args = step
        return Reply(content="", tool_calls=[ToolCall(id=f"mock_{self.i}", name=name, arguments=args)])
