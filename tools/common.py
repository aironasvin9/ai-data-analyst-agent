"""Shared pieces: typed tool errors, the dataset allowlist and the per-run result store."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from config import settings


class ToolError(Exception):
    """A structured error returned to the agent. `code` is machine-readable, `hint` says how to fix it."""

    def __init__(self, code: str, message: str, hint: str = "", retryable: bool = False, details: dict | None = None):
        super().__init__(message)
        self.code, self.message, self.hint, self.retryable = code, message, hint, retryable
        self.details = details or {}

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"error": self.code, "message": self.message, "retryable": self.retryable}
        if self.hint:
            d["hint"] = self.hint
        if self.details:
            d["details"] = self.details
        return d


_DATASET_CACHE: dict[str, pd.DataFrame] = {}


def load_dataset(dataset_id: str) -> pd.DataFrame:
    """Read-only access to an allowlisted dataset. Types are kept as read from the CSV (strings stay strings)."""
    if dataset_id not in settings.datasets:
        raise ToolError("UNKNOWN_DATASET", f"No dataset with id '{dataset_id}'.",
                        hint=f"Available datasets: {sorted(settings.datasets)}")
    if dataset_id not in _DATASET_CACHE:
        path: Path = settings.datasets[dataset_id]
        if not path.exists():
            raise ToolError("DATASET_MISSING", f"Dataset file for '{dataset_id}' not found.",
                            hint="Run `python data/generate_dataset.py` first.")
        _DATASET_CACHE[dataset_id] = pd.read_csv(path, dtype=str, keep_default_na=False)
    return _DATASET_CACHE[dataset_id].copy()


@dataclass
class StoredResult:
    result_id: str
    df: pd.DataFrame
    source: str
    operation: dict
    lineage: list[dict] = field(default_factory=list)  # operations from the dataset to this result
    warnings: list[str] = field(default_factory=list)


class ResultStore:
    """Intermediate results of one run, referenced by id in later tool calls."""

    def __init__(self) -> None:
        self._items: dict[str, StoredResult] = {}
        self._n = 0

    def put(self, df: pd.DataFrame, source: str, operation: dict, parent: StoredResult | None, warnings: list[str]) -> StoredResult:
        self._n += 1
        rid = f"r{self._n}"
        lineage = (parent.lineage if parent else []) + [operation]
        item = StoredResult(rid, df, source, operation, lineage, warnings)
        self._items[rid] = item
        return item

    def get(self, result_id: str) -> StoredResult:
        if result_id not in self._items:
            raise ToolError("UNKNOWN_RESULT", f"No result with id '{result_id}'.",
                            hint=f"Known result ids: {sorted(self._items) or 'none yet'}; or use a dataset id.")
        return self._items[result_id]

    def resolve(self, source: str) -> tuple[pd.DataFrame, StoredResult | None, str]:
        """A source is a dataset id or a result id. Returns (df, parent result or None, dataset id)."""
        if source in settings.datasets:
            return load_dataset(source), None, source
        item = self.get(source)
        return item.df.copy(), item, item.source

    def ids(self) -> list[str]:
        return list(self._items)


def df_preview(df: pd.DataFrame, max_rows: int = 10) -> list[dict]:
    head = df.head(max_rows)
    out = []
    for rec in head.to_dict(orient="records"):
        out.append({k: (None if (isinstance(v, float) and pd.isna(v)) else (v.item() if hasattr(v, "item") else v))
                    for k, v in rec.items()})
    return out
