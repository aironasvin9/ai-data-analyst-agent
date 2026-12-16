"""Tool 3: validate_result — deterministic checks of a result against the task's declared constraints.

Design rule (no answer leakage): the validator never recomputes the requested aggregate. It checks
(1) constraints, by EFFECT: the agent's recorded operations are replayed on the raw data up to the first
    aggregation, and that intermediate table is inspected: are all rows inside the date range, do all
    statuses belong to the allowed set, are duplicates and invalid prices gone, is the grouping present;
(2) sample size: independently recounts distinct orders per group under the declared constraints and
    reports groups below the minimum;
(3) integrity: empty results, missing values in numeric columns, the status-spelling trap;
(4) claim consistency: the claimed answer must appear in the referenced result.
The constraint spec it reads is the structured mirror of the question text (task["constraints"]).
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from .common import ResultStore, StoredResult, ToolError, load_dataset


def _issue(code: str, message: str, suggestion: str = "", **details) -> dict:
    d = {"code": code, "message": message}
    if details:
        d["details"] = details
    if suggestion:
        d["suggestion"] = suggestion
    return d


def _ops(item: StoredResult, name: str) -> list[dict]:
    return [o for o in item.lineage if o.get("operation") == name]


def pre_aggregation_frame(item: StoredResult) -> pd.DataFrame | None:
    """Replay the recorded operations on the raw dataset up to (not including) the first groupby/pivot.
    The checks look at the EFFECT of the agent's steps on this table, not at how the calls were written."""
    from .analyze import apply_operation

    df = load_dataset(item.source)
    try:
        for o in item.lineage:
            if o.get("operation") in ("groupby", "pivot"):
                break
            df, _ = apply_operation(df, o)
    except Exception:  # a replay problem must never crash validation
        return None
    return df


def _constrained_raw(dataset_id: str, c: dict) -> pd.DataFrame:
    """The raw dataset with the declared constraints applied by the validator's own code (for group counts)."""
    df = load_dataset(dataset_id)
    if c.get("dedupe"):
        df = df.drop_duplicates()
    if c.get("date_range"):
        d = pd.to_datetime(df["order_date"], errors="coerce", format="mixed")
        df = df[(d >= pd.Timestamp(c["date_range"][0])) & (d <= pd.Timestamp(c["date_range"][1]))]
    st = df["status"].astype(str).str.strip().str.lower()
    if c.get("status_in"):
        df = df[st.isin([x.lower() for x in c["status_in"]])]
    elif c.get("exclude_status"):
        df = df[~st.isin([x.lower() for x in c["exclude_status"]])]
    if c.get("valid_price"):
        p = pd.to_numeric(df["unit_price"], errors="coerce")
        df = df[p > 0]
    return df


def validate_result(store: ResultStore, result_id: str, claimed_answer: str | None, constraints: dict[str, Any]) -> dict:
    item = store.get(result_id)
    df = item.df
    issues: list[dict] = []
    checks: list[str] = []
    c = constraints or {}
    raw = load_dataset(item.source)
    pre = pre_aggregation_frame(item)

    def has(col: str) -> bool:
        return pre is not None and col in pre.columns

    # (1) constraint checks on the pre-aggregation table
    if c.get("date_range"):
        checks.append("date_range")
        lo, hi = pd.Timestamp(c["date_range"][0]), pd.Timestamp(c["date_range"][1])
        if has("order_date"):
            d = pd.to_datetime(pre["order_date"], errors="coerce", format="mixed")
            outside = int(((d < lo) | (d > hi)).sum())
            if outside or len(pre) == 0:
                issues.append(_issue("DATE_RANGE_NOT_APPLIED", f"The data behind this result is not restricted to {c['date_range'][0]}..{c['date_range'][1]} "
                                     f"({outside} rows fall outside).", "Apply date_filter on order_date with these exact bounds before aggregating."))
        else:
            issues.append(_issue("DATE_RANGE_UNVERIFIABLE", "order_date is no longer in the data behind this result, so the date range cannot be checked.",
                                 "Apply date_filter before removing columns or aggregating."))
    if c.get("status_in"):
        checks.append("status_filter")
        wanted = {x.lower() for x in c["status_in"]}
        if has("status"):
            st = pre["status"].astype(str).str.strip().str.lower()
            bad = int((~st.isin(wanted)).sum())
            if bad or len(pre) == 0:
                issues.append(_issue("STATUS_FILTER_MISSING", f"The data behind this result still contains {bad} rows whose status is not in {c['status_in']}.",
                                     "Filter status (case-insensitively: cast to lowercase first, or use operator 'in' with every spelling) before aggregating."))
            else:
                variants = sorted(v for v in raw["status"].astype(str).unique() if v != v.lower() and v.lower() in wanted)
                lowered = any(o.get("column") == "status" and o.get("to") == "lowercase" for o in _ops(item, "cast"))
                if variants and not lowered and not pre["status"].astype(str).isin(variants).any():
                    issues.append(_issue("STATUS_CASE_INCONSISTENT", f"status also appears as {variants[:3]} in the data; a case-sensitive filter drops those rows.",
                                         "cast(column='status', to='lowercase') before filtering, or include every spelling.", inconsistent_values=variants[:6]))
        else:
            issues.append(_issue("STATUS_UNVERIFIABLE", "status is no longer in the data behind this result, so the status filter cannot be checked.",
                                 "Filter status before removing columns or aggregating."))
    if c.get("exclude_status"):
        checks.append("status_exclusion")
        ex = {x.lower() for x in c["exclude_status"]}
        if has("status"):
            st = pre["status"].astype(str).str.strip().str.lower()
            bad = int(st.isin(ex).sum())
            if bad:
                issues.append(_issue("STATUS_EXCLUSION_MISSING", f"{bad} rows with status in {c['exclude_status']} are still present.",
                                     "Add filter(column='status', operator='not_in', value=[...]) (cast status to lowercase first)."))
        else:
            issues.append(_issue("STATUS_UNVERIFIABLE", "status is no longer in the data behind this result, so the exclusion cannot be checked.",
                                 "Exclude statuses before removing columns or aggregating."))
    if c.get("dedupe"):
        checks.append("dedupe")
        if pre is not None:
            cols = [col for col in raw.columns if col in pre.columns]
            dup = int(pre[cols].duplicated().sum()) if cols else 0
            if dup:
                issues.append(_issue("DUPLICATES_NOT_REMOVED", f"{dup} exact duplicate rows are still present in the data behind this result.",
                                     "Apply dedupe on the dataset before filtering and aggregating.", duplicate_rows_in_dataset=int(raw.duplicated().sum())))
        elif not _ops(item, "dedupe"):
            issues.append(_issue("DUPLICATES_NOT_REMOVED", "No dedupe step was applied.", "Apply dedupe on the dataset before filtering and aggregating."))
    if c.get("valid_price"):
        checks.append("valid_price")
        if has("unit_price"):
            pnum = pd.to_numeric(pre["unit_price"], errors="coerce")
            bad = int((pnum.isna() | (pnum <= 0)).sum())
            if bad:
                issues.append(_issue("INVALID_PRICES_NOT_EXCLUDED", f"{bad} rows with missing, non-numeric or non-positive unit_price are still present.",
                                     "Apply filter(column='unit_price', operator='>', value=0) (non-numeric values count as missing)."))
        else:
            issues.append(_issue("PRICE_UNVERIFIABLE", "unit_price is no longer in the data behind this result, so invalid prices cannot be checked.",
                                 "Exclude invalid prices before removing columns or aggregating."))
    if c.get("group_by"):
        checks.append("grouping")
        if c["group_by"] not in df.columns:
            issues.append(_issue("GROUP_COLUMN_MISSING", f"The result has no '{c['group_by']}' column; the question asks per {c['group_by']}.",
                                 f"groupby with by=['{c['group_by']}']."))

    if c.get("metric"):
        checks.append("metric")
        problem = _metric_problem(item, c["metric"])
        if problem and c["metric"] == "lines" and not _ops(item, "groupby") and _claim_is_row_count(df, claimed_answer):
            problem = None  # scoring v2 (16 Dec): reading the row count of a filtered result IS a count of lines (mid-term test-022)
        if problem:
            issues.append(_issue("METRIC_MISMATCH", problem, _METRIC_HINT[c["metric"]]))

    # (2) minimum sample size per group, recounted independently under the declared constraints
    m = c.get("min_orders_per_group")
    if m and c.get("group_by") in df.columns:
        checks.append("min_orders_per_group")
        g = c["group_by"]
        base = _constrained_raw(item.source, c)
        counts = base.groupby(g)[m.get("order_column", "order_id")].nunique()
        present = [str(x) for x in df[g].dropna().unique()]
        below = {k: int(counts.get(k, 0)) for k in present if counts.get(k, 0) < m["min"]}
        if below:
            issues.append(_issue("MIN_ORDER_COUNT_VIOLATION", f"{len(below)} group(s) in the result have fewer than {m['min']} orders.",
                                 f"Count distinct orders per {g} and keep only groups with at least {m['min']} before ranking.",
                                 groups_below_minimum=below))

    # (3) integrity
    checks.append("integrity")
    if len(df) == 0:
        issues.append(_issue("EMPTY_RESULT", "The result has no rows.", "Check filter values (status spelling, date format, column names)."))
    else:
        num_cols = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
        nan_cols = {col: int(df[col].isna().sum()) for col in num_cols if df[col].isna().any()}
        if nan_cols:
            issues.append(_issue("MISSING_VALUES_IN_RESULT", f"Numeric columns contain missing values: {nan_cols}.",
                                 "dropna on the relevant columns or exclude invalid rows before aggregating."))
        if c.get("group_by") in df.columns:
            blank = df[c["group_by"]].isna() | (df[c["group_by"]].astype(str).str.strip() == "")
            if blank.any():
                issues.append(_issue("MISSING_GROUP_VALUE", f"{int(blank.sum())} row(s) have an empty '{c['group_by']}'.",
                                     f"dropna on '{c['group_by']}' before grouping."))

    # (4) claim consistency
    if claimed_answer not in (None, ""):
        checks.append("claim_in_result")
        if not _claim_in_result(df, str(claimed_answer)):
            import re
            if re.search(r"[\d)]\s*[-+*/]\s*[\d(]", str(claimed_answer)):
                sugg = (f"'{claimed_answer}' is a formula, not a value. Compute it with run_analysis(source='{result_id}', operation='derive', "
                        f"new_column='answer', expression='<column> / <column>') using this result's column names {list(df.columns)}, then report the number.")
            else:
                sugg = "Read the value from the result rows (after sorting) or reference the right result id."
            issues.append(_issue("CLAIM_NOT_IN_RESULT", f"The claimed answer '{claimed_answer}' does not appear in result {result_id}.", sugg))
    return {"valid": not issues, "checks_run": checks, "issue_count": len(issues), "issues": issues}


_METRIC_HINT = {
    "revenue": "derive(new_column='revenue', expression='quantity * unit_price') and then aggregate that column with func='sum'.",
    "orders": "aggregate order_id with func='nunique' (orders are distinct order_id values).",
    "quantity": "aggregate quantity with func='sum'.",
    "aov": "groupby with sum of the derived revenue column and nunique of order_id, then derive(expression='<revenue sum> / <order count>').",
    "lines": "aggregate any column with func='count'.",
    "customers": "aggregate customer_id with func='nunique'.",
}


def _metric_problem(item: StoredResult, metric: str) -> str | None:
    """Does the aggregation in the lineage compute the metric the question defines? (definition check, not a value check)"""
    derived = {o.get("new_column"): str(o.get("expression", "")) for o in _ops(item, "derive")}
    gb_idx = [i for i, o in enumerate(item.lineage) if o.get("operation") == "groupby"]
    if not gb_idx:
        return f"The question asks for {metric}, but this result was not produced by an aggregation (groupby)."
    last = gb_idx[-1]
    aggs = [a for a in (item.lineage[last].get("aggregations") or []) if isinstance(a, dict)]
    # aggregations in earlier groupbys may feed the last one (e.g. per-order then overall); accept those too
    all_aggs = [a for i in gb_idx for a in (item.lineage[i].get("aggregations") or []) if isinstance(a, dict)]

    def is_revenue(col: str) -> bool:
        e = derived.get(col, "")
        return "quantity" in e and "unit_price" in e

    revenue_sum = any(a.get("func") == "sum" and is_revenue(a.get("column")) for a in all_aggs)
    order_count = any(a.get("func") == "nunique" and a.get("column") == "order_id" for a in all_aggs)
    if metric == "revenue":
        if not revenue_sum:
            return "The question defines revenue as quantity * unit_price, but no aggregation sums such a column " \
                   f"(aggregated: {[(a.get('func'), a.get('column')) for a in aggs]})."
    elif metric == "orders":
        if not order_count:
            return f"The question asks for a count of distinct orders, but no aggregation uses nunique on order_id (aggregated: {[(a.get('func'), a.get('column')) for a in aggs]})."
    elif metric == "quantity":
        if not any(a.get("func") == "sum" and a.get("column") == "quantity" for a in all_aggs):
            return f"The question asks for total quantity, but no aggregation sums quantity (aggregated: {[(a.get('func'), a.get('column')) for a in aggs]})."
    elif metric == "aov":
        ratio = any("/" in o.get("expression", "") for i, o in enumerate(item.lineage) if i > last and o.get("operation") == "derive")
        if not (revenue_sum and order_count and ratio):
            missing = [n for n, ok in (("sum of revenue (quantity * unit_price)", revenue_sum), ("nunique of order_id", order_count),
                                        ("a derive that divides the two", ratio)) if not ok]
            return "Average order value = revenue / distinct orders; missing: " + "; ".join(missing) + "."
    elif metric == "customers":
        if not any(a.get("func") == "nunique" and a.get("column") == "customer_id" for a in all_aggs):
            return "The question asks for distinct customers, but no aggregation uses nunique on customer_id."
    elif metric == "lines":
        if not any(a.get("func") == "count" for a in all_aggs):
            return "The question asks for a count of rows, but no aggregation uses func='count'."
    return None


def _claim_is_row_count(df: pd.DataFrame, claim: str | None) -> bool:
    try:
        return claim is not None and abs(float(str(claim).replace(",", "")) - len(df)) < 0.5
    except ValueError:
        return False


def _claim_in_result(df: pd.DataFrame, claim: str) -> bool:
    claim_l = claim.strip().lower()
    try:
        cv = float(claim.replace(",", ""))
    except ValueError:
        cv = None
    for col in df.columns:
        s = df[col]
        if s.astype(str).str.strip().str.lower().eq(claim_l).any():
            return True
        if cv is not None:
            num = pd.to_numeric(s, errors="coerce").dropna()
            if len(num) and ((num - cv).abs() <= (0.005 * abs(cv) + 0.01)).any():
                return True
    # a list answer: every element must appear
    parts = [p.strip().lower() for p in claim.split(",") if p.strip()]
    if len(parts) > 1:
        return all(any(df[col].astype(str).str.strip().str.lower().eq(p).any() for col in df.columns) for p in parts)
    return False
