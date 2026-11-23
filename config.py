"""Configuration from environment variables (and a local .env file if present). No credentials in code."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
TRACES_DIR = RESULTS_DIR / "traces"
FIGURES_DIR = RESULTS_DIR / "figures"


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader: KEY=VALUE lines, no quotes needed, existing env wins."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv()


@dataclass
class Settings:
    llm_base_url: str = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
    llm_model: str = os.environ.get("LLM_MODEL", "qwen3:8b")
    llm_api_key: str = os.environ.get("LLM_API_KEY", "ollama")
    llm_api_style: str = os.environ.get("LLM_API_STYLE", "ollama")  # "ollama" (native /api/chat, sets context size) or "openai"
    num_ctx: int = int(os.environ.get("LLM_NUM_CTX", "24576"))
    temperature: float = float(os.environ.get("LLM_TEMPERATURE", "0"))
    seed: int = int(os.environ.get("LLM_SEED", "0"))
    request_timeout: float = float(os.environ.get("LLM_TIMEOUT_SECONDS", "600"))
    # agent limits (starting assumptions from the project brief; adjustable)
    max_tool_calls: int = int(os.environ.get("AGENT_MAX_TOOL_CALLS", "20"))
    max_model_turns: int = int(os.environ.get("AGENT_MAX_MODEL_TURNS", "24"))
    max_retries: int = int(os.environ.get("AGENT_MAX_RETRIES", "3"))
    max_total_tokens: int = int(os.environ.get("AGENT_MAX_TOTAL_TOKENS", "400000"))
    max_seconds: float = float(os.environ.get("AGENT_MAX_SECONDS", "900"))
    # cost accounting (EUR per 1M tokens); 0 for local models
    cost_per_m_input: float = float(os.environ.get("LLM_COST_PER_M_INPUT", "0"))
    cost_per_m_output: float = float(os.environ.get("LLM_COST_PER_M_OUTPUT", "0"))
    # datasets the agent may read (allowlist): id -> path
    datasets: dict[str, Path] = field(default_factory=lambda: {"sales": DATA_DIR / "synthetic_sales.csv"})


settings = Settings()
