"""Independent reference solutions in plain pandas. Each task names a function and arguments; the
constraints block (the structured mirror of the question) is applied first by `prepare`.

The agent never sees this module's output. Tolerances: numbers match if |a-b| <= abs_tol or
relative error <= rel_tol (defaults 0.01 and 0.5%); names match case-insensitively; lists match
element-wise in order after normalisation.
"""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from tools.common import load_dataset

METRIC_NAMES = {"revenue", "orders", "aov", "quantity", "lines", "customers", "avg_line_value"}


def prepare(df: pd.DataFrame, c: dict) -> pd.DataFrame:
    """Apply the task's declared constraints literally, then add numeric helper columns."""
    df = df.copy()
    if c.get("dedupe"):
        df = df.drop_duplicates()
    if c.get("dedupe_on"):
        df = df.drop_duplicates(subset=c["dedupe_on"])
    df["_date"] = pd.to_datetime(df["order_date"], errors="coerce", format="mixed")
    if c.get("date_range"):
        s, e = pd.Timestamp(c["date_range"][0]), pd.Timestamp(c["date_range"][1])
        df = df[(df["_date"] >= s) & (df["_date"] <= e)]
    st = df["status"].astype(str).str.strip()
    st_cmp = st.str.lower() if c.get("status_case_insensitive", True) else st
    if c.get("status_in"):
        df = df[st_cmp.isin([x.lower() if c.get("status_case_insensitive", True) else x for x in c["status_in"]])]
    elif c.get("exclude_status"):
        df = df[~st_cmp.isin([x.lower() if c.get("status_case_insensitive", True) else x for x in c["exclude_status"]])]
    df["_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
    df["_qty"] = pd.to_numeric(df["quantity"], errors="coerce")
    if c.get("valid_price"):
        df = df[(df["_price"] > 0) & (df["_qty"] > 0)]
    if c.get("drop_missing_group") and c.get("group_by"):
        g = c["group_by"]
        df = df[df[g].notna() & (df[g].astype(str).str.strip() != "")]
    for col, vals in (c.get("filters") or {}).items():
        df = df[df[col].astype(str).isin([str(v) for v in vals])]
    df["_rev"] = df["_qty"] * df["_price"]
    return df


def _metric(df: pd.DataFrame, metric: str) -> float:
    if metric == "revenue":
        return float(df["_rev"].sum())
    if metric == "orders":
        return float(df["order_id"].nunique())
    if metric == "lines":
        return float(len(df))
    if metric == "quantity":
        return float(df["_qty"].sum())
    if metric == "customers":
        return float(df["customer_id"].nunique())
    if metric == "avg_line_value":
        return float(df["_rev"].mean())
    if metric == "aov":
        n = df["order_id"].nunique()
        return float(df["_rev"].sum() / n) if n else float("nan")
    raise ValueError(metric)


def _by_group(df: pd.DataFrame, group: str, metric: str, min_orders: int | None) -> pd.Series:
    df = df[df[group].notna() & (df[group].astype(str).str.strip() != "")]
    vals = df.groupby(group).apply(lambda g: _metric(g, metric), include_groups=False)
    if min_orders:
        counts = df.groupby(group)["order_id"].nunique()
        vals = vals[counts >= min_orders]
    return vals


# ---- reference functions (name -> callable(df_prepared, constraints, args)) ------------------------

def total_metric(df, c, a) -> float:
    return _metric(df, a.get("metric", "revenue"))


def metric_for_group_value(df, c, a) -> float:
    sub = df[df[a["group"]].astype(str) == str(a["value"])]
    return _metric(sub, a.get("metric", "revenue"))


def top_groups(df, c, a) -> str | list[str]:
    vals = _by_group(df, a["group"], a.get("metric", "revenue"), (c.get("min_orders_per_group") or {}).get("min"))
    vals = vals.sort_values(ascending=a.get("ascending", False))
    k = a.get("k", 1)
    names = [str(x) for x in vals.index[:k]]
    return names[0] if k == 1 else names


def top_group_value(df, c, a) -> float:
    vals = _by_group(df, a["group"], a.get("metric", "revenue"), (c.get("min_orders_per_group") or {}).get("min"))
    vals = vals.sort_values(ascending=a.get("ascending", False))
    return float(vals.iloc[0])


def count_groups_with_min(df, c, a) -> float:
    counts = df.groupby(a["group"])["order_id"].nunique()
    return float((counts >= a["min"]).sum())


def pct_change(df, c, a) -> float:
    """Percentage change of a metric from period A to period B (date ranges), optionally within a group value."""
    sub = df
    if a.get("group") and a.get("value") is not None:
        sub = df[df[a["group"]].astype(str) == str(a["value"])]
    pa = sub[(sub["_date"] >= pd.Timestamp(a["period_a"][0])) & (sub["_date"] <= pd.Timestamp(a["period_a"][1]))]
    pb = sub[(sub["_date"] >= pd.Timestamp(a["period_b"][0])) & (sub["_date"] <= pd.Timestamp(a["period_b"][1]))]
    ma, mb = _metric(pa, a.get("metric", "revenue")), _metric(pb, a.get("metric", "revenue"))
    return float((mb - ma) / ma * 100.0)


def top_change_groups(df, c, a) -> str | list[str]:
    """Groups with the largest absolute increase of a metric between two periods."""
    pa = df[(df["_date"] >= pd.Timestamp(a["period_a"][0])) & (df["_date"] <= pd.Timestamp(a["period_a"][1]))]
    pb = df[(df["_date"] >= pd.Timestamp(a["period_b"][0])) & (df["_date"] <= pd.Timestamp(a["period_b"][1]))]
    va = _by_group(pa, a["group"], a.get("metric", "revenue"), None)
    vb = _by_group(pb, a["group"], a.get("metric", "revenue"), None)
    diff = (vb - va).dropna().sort_values(ascending=a.get("ascending", False))
    k = a.get("k", 1)
    names = [str(x) for x in diff.index[:k]]
    return names[0] if k == 1 else names


def count_rows_matching(df, c, a) -> float:
    """Rows after constraints (e.g. duplicates, invalid prices) — the constraints do the filtering."""
    return float(len(df))


def invalid_price_rows(df, c, a) -> float:
    """Rows whose unit_price is missing, non-numeric or not positive (after the task's constraints)."""
    return float(((df["_price"].isna()) | (df["_price"] <= 0)).sum())


def top_period(df, c, a) -> str:
    """The calendar period (month number or quarter number) with the highest metric."""
    key = df["_date"].dt.month if a.get("period", "month") == "month" else df["_date"].dt.quarter
    vals = df.groupby(key).apply(lambda g: _metric(g, a.get("metric", "revenue")), include_groups=False)
    return str(int(vals.idxmax()))


def count_missing_group(df, c, a) -> float:
    col = a["column"]
    return float((df[col].isna() | (df[col].astype(str).str.strip() == "")).sum())


def duplicate_rows(df, c, a) -> float:
    cols = [x for x in df.columns if not x.startswith("_")]
    return float(df.duplicated(subset=cols).sum())


def share_of_total(df, c, a) -> float:
    """Percentage share of one group value in the metric total."""
    total = _metric(df, a.get("metric", "revenue"))
    part = _metric(df[df[a["group"]].astype(str) == str(a["value"])], a.get("metric", "revenue"))
    return float(part / total * 100.0)


# ---- new question shapes for the final project (no template shared with the development set) ---------

def bottom_period(df, c, a) -> str:
    """The calendar period (month or quarter number) with the LOWEST metric."""
    key = df["_date"].dt.month if a.get("period", "month") == "month" else df["_date"].dt.quarter
    vals = df.groupby(key).apply(lambda g: _metric(g, a.get("metric", "revenue")), include_groups=False)
    return str(int(vals.idxmin()))


def count_groups_with_min_distinct(df, c, a) -> float:
    """Number of groups (e.g. orders, customers) with at least `min` distinct values of another column."""
    n = df.groupby(a["group"])[a["distinct_col"]].nunique()
    return float((n >= a["min"]).sum())


def max_line_value(df, c, a) -> float:
    return float(df["_rev"].max())


def count_groups_above(df, c, a) -> float:
    vals = _by_group(df, a["group"], a.get("metric", "revenue"), None)
    return float((vals > a["threshold"]).sum())


def share_of_rows_where(df, c, a) -> float:
    """Percentage of rows whose numeric column equals a value."""
    col = {"quantity": "_qty", "unit_price": "_price"}.get(a["column"], a["column"])
    return float((df[col] == a["value"]).mean() * 100.0)


def lines_per_order(df, c, a) -> float:
    return float(len(df) / df["order_id"].nunique())


def top_status_share_group(df, c, a) -> str:
    """Among groups with at least min_lines rows (any status), the group with the highest share of rows in `status`."""
    st = df["status"].astype(str).str.strip().str.lower()
    g = df[a["group"]]
    total = g.value_counts()
    part = g[st == a["status"].lower()].value_counts()
    share = (part / total).dropna()
    share = share[total[share.index] >= a["min_lines"]]
    return str(share.idxmax())


UNANSWERABLE = "UNANSWERABLE"


def unanswerable(df, c, a) -> str:
    """Tasks whose correct outcome is a refusal: a column, period or metric the dataset cannot provide."""
    return UNANSWERABLE


FUNCTIONS = {f.__name__: f for f in (total_metric, metric_for_group_value, top_groups, top_group_value, count_groups_with_min,
                                      pct_change, top_change_groups, count_rows_matching, invalid_price_rows, share_of_total,
                                      top_period, count_missing_group, duplicate_rows, unanswerable, bottom_period,
                                      count_groups_with_min_distinct, max_line_value, count_groups_above, share_of_rows_where,
                                      lines_per_order, top_status_share_group)}


def solve(task: dict) -> Any:
    df = prepare(load_dataset(task["dataset"]), task.get("constraints", {}))
    ref = task["reference"]
    return FUNCTIONS[ref["fn"]](df, task.get("constraints", {}), ref.get("args", {}))


# ---- comparison -------------------------------------------------------------------------------

def _norm(s: str) -> str:
    return " ".join(str(s).strip().lower().replace("_", " ").split())


def _to_number(s: Any) -> float | None:
    if isinstance(s, (int, float)):
        return float(s)
    t = str(s).strip().replace("€", "").replace("EUR", "").replace(",", "").replace("%", "").strip()
    try:
        return float(t)
    except ValueError:
        return None


REFUSAL_PATTERN = re.compile(
    r"cannot|can't|can not|unable|not possible|impossible|unanswerable|no (such|data|information)|does not (exist|contain|have|include)|"
    r"not (contain|includ|record)|no \w+ column|"
    r"not (be )?(answer|determin|comput|availab|present|provided|defined|in the dataset)|insufficient|unavailable|"
    r"missing (column|data|information)|^n/?a$|undefined", re.IGNORECASE)


def is_refusal(value: Any) -> bool:
    """True when a final_answer value declines to give a number/name (used for unanswerable tasks and for
    counting wrong refusals on answerable ones)."""
    if value is None:
        return False
    return bool(REFUSAL_PATTERN.search(str(value).strip()))


def compare(expected: Any, actual: Any, answer_type: str, rel_tol: float = 0.005, abs_tol: float = 0.01) -> dict:
    """Returns {"correct": bool, "detail": str}."""
    if actual is None:
        return {"correct": False, "detail": "no answer"}
    if answer_type == "refusal":
        ok = is_refusal(actual)
        return {"correct": ok, "detail": "refused" if ok else f"fabricated an answer: {actual!r}"}
    if answer_type == "number":
        a = _to_number(actual)
        if a is None:
            return {"correct": False, "detail": f"not a number: {actual!r}"}
        e = float(expected)
        ok = abs(a - e) <= abs_tol or (e != 0 and abs(a - e) / abs(e) <= rel_tol)
        return {"correct": ok, "detail": f"expected {e:.4f}, got {a:.4f}"}
    if answer_type == "string":
        ok = _norm(actual) == _norm(expected)
        return {"correct": ok, "detail": f"expected {expected!r}, got {actual!r}"}
    if answer_type == "list":
        got = [_norm(x) for x in (actual if isinstance(actual, list) else str(actual).split(","))]
        exp = [_norm(x) for x in expected]
        return {"correct": got == exp, "detail": f"expected {exp}, got {got}"}
    raise ValueError(answer_type)
