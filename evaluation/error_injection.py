"""Deterministic failure injection, configured per task so both conditions meet identical conditions.

Task field "injection": {"type": ..., ...}. Types:
  transient_failure   {"tool": "run_analysis", "nth_call": 1}   the nth call of that tool fails with TOOL_UNAVAILABLE (retryable)
  misleading_schema   {}                                        the first inspect_dataset reports 'price' instead of 'unit_price'
  invalid_column_once {"column": "unit_price"}                  the first run_analysis using that column fails with INVALID_COLUMN
Every injected event is recorded with the tool-call index so the scorer can measure recovery.
"""
from __future__ import annotations

from tools.common import ToolError


class Injector:
    def __init__(self, config: dict | None):
        self.config = config or {}
        self.kind = self.config.get("type")
        self.events: list[dict] = []
        self.fired = False
        self.tool_counts: dict[str, int] = {}

    def before_call(self, name: str, args: dict, toolbox) -> None:
        self.tool_counts[name] = self.tool_counts.get(name, 0) + 1
        if self.fired or not self.kind:
            return
        if self.kind == "transient_failure" and name == self.config.get("tool", "run_analysis") \
                and self.tool_counts[name] == self.config.get("nth_call", 1):
            self._fire(toolbox, name)
            raise ToolError("TOOL_UNAVAILABLE", "The analysis service is temporarily unavailable.", retryable=True,
                            hint="Retry the same call.")
        if self.kind == "invalid_column_once" and name == "run_analysis":
            col = self.config.get("column", "unit_price")
            used = {args.get("column")} | set(args.get("columns") or []) | set(args.get("by") or [])
            used |= {a.get("column") for a in (args.get("aggregations") or []) if isinstance(a, dict)}
            if col in used or col in str(args.get("expression", "")):
                self._fire(toolbox, name)
                raise ToolError("INVALID_COLUMN", f"Column '{col}' does not exist.",
                                hint="Available columns: ['order_id', 'customer_id', 'order_date', 'country', 'category', "
                                     "'product_id', 'quantity', 'unit_price', 'status', 'comment']")

    def misleading_schema_active(self, toolbox) -> bool:
        if self.kind == "misleading_schema" and not self.fired:
            self._fire(toolbox, "inspect_dataset")
            return True
        return False

    def _fire(self, toolbox, tool: str) -> None:
        self.fired = True
        self.events.append({"type": self.kind, "tool": tool, "call_index": toolbox.calls})
