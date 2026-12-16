"""Tool schemas (as sent to the model), argument validation before dispatch, and the per-run Toolbox."""
from __future__ import annotations

from typing import Any

from .analyze import run_analysis
from .common import ResultStore, ToolError
from .inspect import inspect_dataset
from .validate import validate_result
from .visualize import generate_chart

OPERATION_DOC = (
    "Exactly ONE operation per call. source = a dataset id (e.g. 'sales') or a result id from an earlier call (e.g. 'r2'). "
    "Operations and their arguments: "
    "filter(column, operator, value) with operator in == != > >= < <= in not_in contains is_missing not_missing; "
    "date_filter(column, start, end) inclusive YYYY-MM-DD; "
    "select(columns); "
    "cast(column, to) with to in number|date|string|lowercase; "
    "dropna(columns?); "
    "dedupe(columns?) removes duplicate rows; "
    "derive(new_column, expression) arithmetic on columns e.g. 'quantity * unit_price' or 'year(order_date)'; "
    "groupby(by, aggregations) with aggregations like [{\"column\": \"revenue\", \"func\": \"sum\", \"as\": \"total\"}], func in sum mean count nunique min max; "
    "by=[] aggregates the whole table into one row; "
    "sort(by, descending); limit(n); pivot(index, pivot_columns, values). "
    "Numeric operations treat non-numeric text as missing and report a warning. Returns the result id, row count and the first rows. "
    "Argument format: aggregations is a list of objects {\"column\": <column>, \"func\": <sum|mean|count|nunique|min|max>, \"as\": <new name>}; "
    "by is a list of column names, or [] for one row over the whole table; sort takes by (list) and descending (true/false). "
    "Count distinct values of a column with func nunique. Answer exactly the question asked, nothing else."
)

TOOL_SPECS: dict[str, dict[str, Any]] = {
    "inspect_dataset": {
        "description": "Describe a dataset: columns, how they were read, missing/empty counts, numeric profile, example rows, duplicate count and notes. Call this first.",
        "parameters": {"type": "object", "properties": {"dataset_id": {"type": "string", "description": "e.g. 'sales'"}}, "required": ["dataset_id"]},
    },
    "run_analysis": {
        "description": OPERATION_DOC,
        "parameters": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "operation": {"type": "string", "enum": ["filter", "date_filter", "select", "cast", "dropna", "dedupe", "derive", "groupby", "sort", "limit", "pivot"]},
                "column": {"type": "string"},
                "operator": {"type": "string", "enum": ["==", "!=", ">", ">=", "<", "<=", "in", "not_in", "contains", "is_missing", "not_missing"]},
                "value": {"description": "A string, number, or list of strings for in/not_in."},
                "columns": {"type": "array", "items": {"type": "string"}},
                "start": {"type": "string"}, "end": {"type": "string"},
                "to": {"type": "string", "enum": ["number", "date", "string", "lowercase"]},
                "new_column": {"type": "string"}, "expression": {"type": "string"},
                "by": {"type": "array", "items": {"type": "string"}},
                "aggregations": {"type": "array", "items": {"type": "object", "properties": {
                    "column": {"type": "string"}, "func": {"type": "string", "enum": ["sum", "mean", "count", "nunique", "min", "max"]}, "as": {"type": "string"}},
                    "required": ["column", "func"]}},
                "descending": {"type": "boolean"}, "n": {"type": "integer", "minimum": 1},
                "index": {"type": "string"}, "pivot_columns": {"type": "string"}, "values": {"type": "string"},
            },
            "required": ["source", "operation"],
        },
    },
    "validate_result": {
        "description": "Check a result against the task's constraints (date range, status filters, duplicates, invalid prices, minimum orders per group, missing values) and check that your intended answer appears in it. Returns valid=true or a list of issues with codes and suggestions. Use before final_answer and after fixing issues.",
        "parameters": {"type": "object", "properties": {"result_id": {"type": "string"}, "claimed_answer": {"type": "string", "description": "The value you intend to report."}}, "required": ["result_id"]},
    },
    "generate_chart": {
        "description": "Save a chart (bar, line, histogram, scatter) of a result with at most 500 rows. Only when a chart adds value.",
        "parameters": {"type": "object", "properties": {"result_id": {"type": "string"}, "chart_type": {"type": "string", "enum": ["bar", "line", "histogram", "scatter"]},
                                                        "x": {"type": "string"}, "y": {"type": "string"}, "title": {"type": "string"}}, "required": ["result_id", "chart_type"]},
    },
    "final_answer": {
        "description": "Finish the task. value = the single number, name, or comma-separated list the question asks for (just the value, no units or sentences). evidence_result_id = the result the value was read from.",
        "parameters": {"type": "object", "properties": {"value": {"type": "string"}, "explanation": {"type": "string", "description": "One or two sentences: how the value was computed."},
                                                        "evidence_result_id": {"type": "string"}}, "required": ["value", "explanation"]},
    },
}

CLOSED_BOOK_TOOLS = ["final_answer"]  # condition Z: no access to the data at all (mid-term "closed-book" baseline)
BASELINE_TOOLS = ["inspect_dataset", "run_analysis", "generate_chart", "final_answer"]
SELF_CORRECTING_TOOLS = ["inspect_dataset", "run_analysis", "validate_result", "generate_chart", "final_answer"]
# V: ablation of B — the same validator, but its reply is reduced to valid/invalid (no codes, messages or suggestions)
TOOLS_BY_CONDITION = {"Z": CLOSED_BOOK_TOOLS, "A": BASELINE_TOOLS, "B": SELF_CORRECTING_TOOLS, "V": SELF_CORRECTING_TOOLS}
VALIDATOR_DESCRIPTION_V = ("Check a result against the task's conditions and whether your intended answer appears in it. "
                           "Returns only valid=true or valid=false. Use before final_answer and after fixing the analysis.")


def tool_definitions(names: list[str]) -> list[dict]:
    return [{"type": "function", "function": {"name": n, **TOOL_SPECS[n]}} for n in names]


def _check_type(name: str, val: Any, prop: dict) -> Any:
    t = prop.get("type")
    if t is None:
        return val
    if t == "string":
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return str(val)
        if not isinstance(val, str):
            raise ToolError("INVALID_ARGUMENT_TYPE", f"'{name}' must be a string, got {type(val).__name__}.")
        if "enum" in prop and val not in prop["enum"]:
            hint = ""
            if name == "operator" and val.lower() in ("between", "date_filter", "range", "in_range"):
                hint = "For a date range use operation='date_filter' with column, start and end (YYYY-MM-DD) instead of a filter."
            raise ToolError("INVALID_ARGUMENT_VALUE", f"'{name}' must be one of {prop['enum']}, got '{val}'.", hint=hint)
        return val
    if t == "integer":
        if isinstance(val, bool) or not isinstance(val, (int, float)) or int(val) != val:
            if isinstance(val, str) and val.strip().isdigit():
                val = int(val)
            else:
                raise ToolError("INVALID_ARGUMENT_TYPE", f"'{name}' must be an integer, got {val!r}.")
        val = int(val)
        if "minimum" in prop and val < prop["minimum"]:
            raise ToolError("INVALID_ARGUMENT_VALUE", f"'{name}' must be >= {prop['minimum']}.")
        return val
    if t == "boolean":
        if isinstance(val, str) and val.lower() in ("true", "false"):
            return val.lower() == "true"
        if not isinstance(val, bool):
            raise ToolError("INVALID_ARGUMENT_TYPE", f"'{name}' must be true or false.")
        return val
    if t == "array":
        if isinstance(val, str):
            val = [x.strip() for x in val.split(",") if x.strip()]
        if not isinstance(val, list):
            raise ToolError("INVALID_ARGUMENT_TYPE", f"'{name}' must be a list.")
        item = prop.get("items", {})
        if item.get("type") == "string":
            val = [str(x) for x in val]
        return val
    return val


def validate_args(name: str, args: Any) -> dict:
    if name not in TOOL_SPECS:
        raise ToolError("UNKNOWN_TOOL", f"No tool named '{name}'.", hint=f"Available tools: {list(TOOL_SPECS)}")
    if not isinstance(args, dict):
        raise ToolError("INVALID_ARGUMENTS", "Arguments must be a JSON object.")
    spec = TOOL_SPECS[name]["parameters"]
    props = spec["properties"]
    clean: dict[str, Any] = {}
    for k, v in args.items():
        if k not in props:
            ops = TOOL_SPECS["run_analysis"]["parameters"]["properties"]["operation"]["enum"]
            if name == "run_analysis" and k in ops:
                raise ToolError("ONE_OPERATION_PER_CALL", f"'{k}' is an operation, not an argument; run_analysis does exactly one operation per call.",
                                hint=f"Call run_analysis(source=..., operation='{k}', <its arguments>) first, then use the returned result id "
                                     f"as source in the next call.")
            raise ToolError("UNKNOWN_ARGUMENT", f"'{k}' is not an argument of {name}.", hint=f"Allowed: {list(props)}")
        if v is None:
            continue
        clean[k] = _check_type(k, v, props[k])
    for r in spec.get("required", []):
        if r not in clean or clean[r] == "":
            raise ToolError("MISSING_ARGUMENT", f"{name} requires '{r}'.", hint=f"Required: {spec['required']}")
    return clean


class Toolbox:
    """All tools of one run share a result store, the task's constraint spec and the injection schedule."""

    def __init__(self, task: dict, condition: str, run_id: str, injector=None):
        self.task = task
        self.condition = condition
        self.run_id = run_id
        self.store = ResultStore()
        self.injector = injector
        self.tool_names = TOOLS_BY_CONDITION.get(condition, BASELINE_TOOLS)
        self.calls = 0
        self.invalid_calls = 0
        self.final: dict | None = None
        self.done = False

    def definitions(self) -> list[dict]:
        defs = tool_definitions(self.tool_names)
        if self.condition == "V":
            for d in defs:
                if d["function"]["name"] == "validate_result":
                    d["function"]["description"] = VALIDATOR_DESCRIPTION_V
        return defs

    def call(self, name: str, raw_args: Any) -> dict:
        self.calls += 1
        if self.done:
            raise ToolError("TASK_ENDED", "The task already ended with final_answer.")
        try:
            args = validate_args(name, raw_args)
        except ToolError:
            self.invalid_calls += 1
            raise
        if name not in self.tool_names:
            self.invalid_calls += 1
            raise ToolError("TOOL_NOT_AVAILABLE", f"'{name}' is not available in this run.", hint=f"Available: {self.tool_names}")
        if self.injector is not None:
            self.injector.before_call(name, args, self)  # may raise a ToolError (injected failure)
        if name == "inspect_dataset":
            misleading = bool(self.injector and self.injector.misleading_schema_active(self))
            return inspect_dataset(self.store, args["dataset_id"], misleading=misleading)
        if name == "run_analysis":
            try:
                return run_analysis(self.store, args)
            except ToolError as e:
                if e.code in ("MISSING_ARGUMENT", "INVALID_ARGUMENT", "INVALID_OPERATOR", "INVALID_AGGREGATION", "INVALID_EXPRESSION"):
                    self.invalid_calls += 1
                raise
        if name == "validate_result":
            out = validate_result(self.store, args["result_id"], args.get("claimed_answer"), self.task.get("constraints", {}))
            if self.condition == "V":  # ablation: verdict only, no feedback content
                return {"valid": out["valid"]}
            return out
        if name == "generate_chart":
            return generate_chart(self.store, args["result_id"], args["chart_type"], args.get("x"), args.get("y"),
                                  args.get("title", ""), run_id=self.run_id)
        if name == "final_answer":
            import re
            if re.search(r"[\d)]\s*[-+*/]\s*[\d(]", args["value"]):
                self.invalid_calls += 1
                raise ToolError("VALUE_IS_EXPRESSION", "value must be a computed number, not a formula.",
                                hint="Compute it with run_analysis (operation='derive' on a one-row result, e.g. expression='(b - a) / a * 100') "
                                     "and report the resulting number.")
            self.final = {"value": args["value"], "explanation": args.get("explanation", ""),
                          "evidence_result_id": args.get("evidence_result_id")}
            self.done = True
            return {"status": "recorded", "value": args["value"]}
        raise ToolError("UNKNOWN_TOOL", f"No tool named '{name}'.")
