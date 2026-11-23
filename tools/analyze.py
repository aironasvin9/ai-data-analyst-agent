"""Tool 2: run_analysis — one validated operation per call on a dataset or an earlier result.

Operations (all arguments flat; unused ones are ignored but unknown names are rejected by the schema):
  filter      column, operator, value           keep rows where column <op> value
  date_filter column, start, end                keep rows with start <= date(column) <= end (inclusive, YYYY-MM-DD)
  select      columns                           keep only these columns
  cast        column, to                        to: number | date | string | lowercase (non-convertible -> missing)
  dropna      columns (optional)                drop rows with missing values in the columns (all columns if omitted)
  dedupe      columns (optional)                drop exact duplicate rows (or duplicates on the given columns)
  derive      new_column, expression            arithmetic on columns: + - * / ( ), numbers, year(c) month(c) quarter(c)
  groupby     by, aggregations                  aggregations: [{"column","func","as"}], func: sum mean count nunique min max;
                                                by=[] aggregates the whole table into one row
  sort        by, descending                    sort rows
  limit       n                                 keep the first n rows
  pivot       index, pivot_columns, values      wide table of sum(values) with one column per pivot value
No arbitrary code runs: expressions are parsed into a whitelisted AST.
"""
from __future__ import annotations

import ast
import operator as op
from typing import Any

import numpy as np
import pandas as pd

from .common import ResultStore, StoredResult, ToolError, df_preview

OPERATORS = {"==", "!=", ">", ">=", "<", "<=", "in", "not_in", "contains", "is_missing", "not_missing"}
AGG_FUNCS = {"sum", "mean", "count", "nunique", "min", "max"}
CAST_TARGETS = {"number", "date", "string", "lowercase"}
PREVIEW_FULL_ROWS = 25


def _require(args: dict, *names: str) -> None:
    missing = [n for n in names if args.get(n) in (None, "", [])]
    if missing:
        raise ToolError("MISSING_ARGUMENT", f"Operation '{args.get('operation')}' needs: {', '.join(missing)}.",
                        hint="See the run_analysis description for the arguments of each operation.")


OP_ARGS = {
    "filter": {"column", "operator", "value"}, "date_filter": {"column", "start", "end"}, "select": {"columns"},
    "cast": {"column", "to"}, "dropna": {"columns"}, "dedupe": {"columns"}, "derive": {"new_column", "expression"},
    "groupby": {"by", "aggregations"}, "sort": {"by", "descending"}, "limit": {"n"},
    "pivot": {"index", "pivot_columns", "values"},
}
AGG_KEYS = {"column", "func", "as"}


def _col(df: pd.DataFrame, name: str) -> str:
    if name not in df.columns:
        if any(ch in str(name) for ch in "*/+-()"):
            raise ToolError("INVALID_COLUMN", f"'{name}' is an expression, not a column.",
                            hint="First run operation='derive' with new_column and expression (e.g. new_column='revenue', "
                                 "expression='quantity * unit_price'), then use the new column in the next call.",
                            details={"columns": list(df.columns)})
        raise ToolError("INVALID_COLUMN", f"Column '{name}' does not exist.",
                        hint=f"Available columns: {list(df.columns)}", details={"columns": list(df.columns)})
    return name


def _to_num(df: pd.DataFrame, col: str, warnings: list[str]) -> pd.Series:
    s = df[col]
    if pd.api.types.is_numeric_dtype(s):
        return s
    num = pd.to_numeric(s, errors="coerce")
    bad = int(num.isna().sum() - s.isna().sum())
    if bad:
        warnings.append(f"{bad} non-numeric value(s) in '{col}' were treated as missing.")
    return num


def _to_date(df: pd.DataFrame, col: str, warnings: list[str]) -> pd.Series:
    s = df[col]
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    d = pd.to_datetime(s, errors="coerce", format="mixed")
    bad = int(d.isna().sum() - s.isna().sum())
    if bad:
        warnings.append(f"{bad} unparseable date(s) in '{col}' were treated as missing.")
    return d


# ---- safe expressions ---------------------------------------------------
_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv}
_FUNCS = {"year": lambda s: s.dt.year, "month": lambda s: s.dt.month, "quarter": lambda s: s.dt.quarter,
          "day": lambda s: s.dt.day, "abs": lambda s: s.abs(), "round": lambda s: s.round(2)}
_DATE_FUNCS = {"year", "month", "quarter", "day"}


def safe_eval(expr: str, df: pd.DataFrame, warnings: list[str]) -> pd.Series:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ToolError("INVALID_EXPRESSION", f"Cannot parse expression '{expr}': {e.msg}.",
                        hint="Use column names, numbers, + - * / and year()/month()/quarter().")

    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            return _to_num(df, _col(df, node.id), warnings)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            return _BIN[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and len(node.args) == 1:
            fn = node.func.id
            arg = node.args[0]
            if fn in _DATE_FUNCS:
                if not isinstance(arg, ast.Name):
                    raise ToolError("INVALID_EXPRESSION", f"{fn}() takes a column name.")
                return _FUNCS[fn](_to_date(df, _col(df, arg.id), warnings))
            return _FUNCS[fn](ev(arg))
        raise ToolError("INVALID_EXPRESSION", f"Unsupported element in expression '{expr}'.",
                        hint="Allowed: column names, numbers, + - * / ( ), year(col), month(col), quarter(col), abs(), round().")

    result = ev(tree)
    if not isinstance(result, pd.Series):
        result = pd.Series(result, index=df.index)
    return result


# ---- the operation -------------------------------------------------------
def apply_operation(df: pd.DataFrame, args: dict) -> tuple[pd.DataFrame, list[str]]:
    w: list[str] = []
    o = args["operation"]
    if o not in OP_ARGS:
        raise ToolError("INVALID_OPERATION", f"Operation '{o}' is not supported.",
                        hint="Use filter, date_filter, select, cast, dropna, dedupe, derive, groupby, sort, limit or pivot.")
    extra = sorted(set(args) - OP_ARGS[o] - {"source", "operation"})
    if extra:
        raise ToolError("IRRELEVANT_ARGUMENT", f"Operation '{o}' does not use {extra}; they would be ignored.",
                        hint=f"'{o}' takes only: {sorted(OP_ARGS[o])}. Remove the others or choose the operation they belong to.")
    if o == "filter":
        _require(args, "column", "operator")
        c = _col(df, args["column"])
        opr = args["operator"]
        if opr not in OPERATORS:
            raise ToolError("INVALID_OPERATOR", f"Operator '{opr}' is not supported.", hint=f"Use one of {sorted(OPERATORS)}.")
        v = args.get("value")
        if opr in ("is_missing", "not_missing"):
            mask = df[c].isna() | (df[c].astype(str).str.strip() == "")
            df = df[mask] if opr == "is_missing" else df[~mask]
        elif opr in ("in", "not_in"):
            if not isinstance(v, list):
                v = [x.strip() for x in str(v).split(",")]
            vals = [str(x) for x in v]
            mask = df[c].astype(str).isin(vals)
            df = df[mask] if opr == "in" else df[~mask]
        elif opr == "contains":
            df = df[df[c].astype(str).str.contains(str(v), case=False, na=False)]
        elif opr in ("==", "!="):
            num_v = pd.to_numeric(pd.Series([v]), errors="coerce").iloc[0]
            if pd.api.types.is_numeric_dtype(df[c]) or (not isinstance(v, str) and not pd.isna(num_v)):
                mask = _to_num(df, c, w) == float(v)
            else:
                mask = df[c].astype(str) == str(v)
            df = df[mask] if opr == "==" else df[~mask]
        else:
            fn = {">": op.gt, ">=": op.ge, "<": op.lt, "<=": op.le}[opr]
            if v is None:
                raise ToolError("MISSING_ARGUMENT", "filter needs 'value' for this operator.")
            if pd.api.types.is_datetime64_any_dtype(df[c]) or (isinstance(v, str) and len(v) == 10 and v[4] == "-"):
                mask = fn(_to_date(df, c, w), pd.Timestamp(v))
            else:
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    raise ToolError("INVALID_ARGUMENT", f"value '{v}' is not a number or an ISO date.")
                mask = fn(_to_num(df, c, w), fv)
            df = df[mask.fillna(False)]
    elif o == "date_filter":
        _require(args, "column", "start", "end")
        c = _col(df, args["column"])
        try:
            start, end = pd.Timestamp(args["start"]), pd.Timestamp(args["end"])
        except (ValueError, TypeError):
            raise ToolError("INVALID_ARGUMENT", "start and end must be dates in YYYY-MM-DD form.")
        d = _to_date(df, c, w)
        df = df[(d >= start) & (d <= end)]
    elif o == "select":
        _require(args, "columns")
        cols = [_col(df, x) for x in args["columns"]]
        df = df[cols]
    elif o == "cast":
        _require(args, "column", "to")
        c = _col(df, args["column"])
        to = args["to"]
        if to not in CAST_TARGETS:
            raise ToolError("INVALID_ARGUMENT", f"to='{to}' is not supported.", hint=f"Use one of {sorted(CAST_TARGETS)}.")
        df = df.copy()
        if to == "number":
            df[c] = _to_num(df, c, w)
        elif to == "date":
            df[c] = _to_date(df, c, w)
        elif to == "string":
            df[c] = df[c].astype(str)
        else:
            df[c] = df[c].astype(str).str.strip().str.lower()
    elif o == "dropna":
        cols = [_col(df, x) for x in (args.get("columns") or list(df.columns))]
        mask = pd.Series(True, index=df.index)
        for c in cols:
            mask &= df[c].notna() & (df[c].astype(str).str.strip() != "")
        df = df[mask]
    elif o == "dedupe":
        cols = [_col(df, x) for x in args["columns"]] if args.get("columns") else None
        before = len(df)
        df = df.drop_duplicates(subset=cols)
        w.append(f"{before - len(df)} duplicate row(s) removed.")
    elif o == "derive":
        _require(args, "new_column", "expression")
        df = df.copy()
        df[args["new_column"]] = safe_eval(args["expression"], df, w)
    elif o == "groupby":
        _require(args, "aggregations")
        by = [_col(df, x) for x in (args.get("by") or [])]  # by=[] aggregates the whole table into one row
        aggs = args["aggregations"]
        if not isinstance(aggs, list) or not aggs:
            raise ToolError("INVALID_ARGUMENT", "aggregations must be a non-empty list of {column, func, as}.")
        named: dict[str, tuple] = {}
        tmp = df.copy()
        for a in aggs:
            if not isinstance(a, dict) or "column" not in a or "func" not in a:
                raise ToolError("INVALID_ARGUMENT", "Each aggregation needs 'column' and 'func'.",
                                hint='Example: {"column": "revenue", "func": "sum", "as": "total_revenue"}')
            if set(a) - AGG_KEYS:
                extra_keys = sorted(set(a) - AGG_KEYS)
                if "expression" in extra_keys or "multiply_by" in extra_keys or "value" in extra_keys:
                    hint = ("Aggregations cannot compute expressions. First call operation='derive' with new_column and expression "
                            "(e.g. new_column='revenue', expression='quantity * unit_price') on the current source, then aggregate the new column "
                            "with func='sum'. A ratio of two aggregates is a derive on the grouped result, e.g. expression='total_revenue / distinct_orders'.")
                else:
                    hint = ("An aggregation has only column, func and as. A ratio of two aggregates (e.g. revenue per order) "
                            "is computed afterwards with operation='derive' on the grouped result, e.g. expression='total / orders'.")
                raise ToolError("INVALID_ARGUMENT", f"Aggregation keys {extra_keys} are not supported.", hint=hint)
            c = _col(df, a["column"])
            f = a["func"]
            if f not in AGG_FUNCS:
                raise ToolError("INVALID_AGGREGATION", f"func '{f}' is not supported.", hint=f"Use one of {sorted(AGG_FUNCS)}.")
            if f in ("sum", "mean", "min", "max"):
                tmp[c] = _to_num(tmp, c, w)
            named[a.get("as") or f"{f}_{c}"] = (c, f)
        if by:
            df = tmp.groupby(by, dropna=False).agg(**named).reset_index()
        else:
            df = pd.DataFrame({name: [getattr(tmp[c], f)()] for name, (c, f) in named.items()})
    elif o == "sort":
        _require(args, "by")
        by = args["by"] if isinstance(args["by"], list) else [args["by"]]
        by = [_col(df, x) for x in by]
        df = df.sort_values(by=by, ascending=not bool(args.get("descending", True)))
    elif o == "limit":
        n = args.get("n")
        if not isinstance(n, int) or n < 1:
            raise ToolError("INVALID_ARGUMENT", "limit needs a positive integer n.")
        df = df.head(n)
    elif o == "pivot":
        _require(args, "index", "pivot_columns", "values")
        idx, pc, val = _col(df, args["index"]), _col(df, args["pivot_columns"]), _col(df, args["values"])
        tmp = df.copy()
        tmp[val] = _to_num(tmp, val, w)
        df = tmp.pivot_table(index=idx, columns=pc, values=val, aggfunc="sum", fill_value=0).reset_index()
        df.columns = [str(c) for c in df.columns]
    else:
        raise ToolError("INVALID_OPERATION", f"Operation '{o}' is not supported.",
                        hint="Use filter, date_filter, select, cast, dropna, dedupe, derive, groupby, sort, limit or pivot.")
    return df.reset_index(drop=True), w


def run_analysis(store: ResultStore, args: dict) -> dict:
    df, parent, dataset_id = store.resolve(args["source"])
    out_df, warnings = apply_operation(df, args)
    op_record = {k: v for k, v in args.items() if v not in (None, "", [])}
    item: StoredResult = store.put(out_df, dataset_id, op_record, parent, warnings)
    n = len(out_df)
    if n == 0:
        warnings.append("The result is empty (0 rows). Check the filter values and column types.")
    preview = df_preview(out_df, PREVIEW_FULL_ROWS if n <= PREVIEW_FULL_ROWS else 10)
    return {"result_id": item.result_id, "operation": args["operation"], "rows": n, "columns": list(out_df.columns),
            "rows_shown": len(preview), "data": preview, "warnings": warnings}
