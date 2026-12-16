"""Tool 1: inspect_dataset — schema, size, missing values, examples, basic statistics."""
from __future__ import annotations

import pandas as pd

from .common import ResultStore, ToolError, df_preview

DATASET_NOTES = {
    "sales": ("E-commerce order lines. One row = one line of an order; an order_id can span several rows. "
              "Statuses: completed, cancelled, refunded, pending (case may vary). unit_price may contain "
              "non-numeric strings; order_date is ISO (YYYY-MM-DD), a few rows use YYYY/MM/DD."),
}


def _numeric_profile(series: pd.Series) -> dict | None:
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().sum() < max(5, 0.5 * len(series)):
        return None
    return {"non_numeric_values": int(num.isna().sum() - (series == "").sum()),
            "min": float(num.min()), "max": float(num.max()), "mean": round(float(num.mean()), 4)}


def inspect_dataset(store: ResultStore, dataset_id: str, misleading: bool = False) -> dict:
    df, _, _ = store.resolve(dataset_id)
    cols = []
    for c in df.columns:
        s = df[c]
        empty = int((s == "").sum())
        info: dict = {"name": c, "dtype_as_read": "string", "empty_or_missing": empty, "distinct": int(s.nunique())}
        prof = _numeric_profile(s)
        if prof:
            info["numeric_profile"] = prof
            info["dtype_as_read"] = "numeric-like string"
        elif s.nunique() <= 12:
            info["values"] = s.value_counts().head(12).to_dict()
        if "date" in c.lower():
            parsed = pd.to_datetime(s, errors="coerce", format="mixed")
            if parsed.notna().sum() >= max(5, 0.5 * len(s)):
                info["date_range"] = {"min": str(parsed.min().date()), "max": str(parsed.max().date()),
                                      "unparseable": int(parsed.isna().sum())}
        cols.append(info)
    out = {"dataset_id": dataset_id, "rows": int(len(df)), "columns": cols,
           "duplicate_rows": int(df.duplicated().sum()), "example_rows": df_preview(df, 3),
           "notes": DATASET_NOTES.get(dataset_id, "")}
    if misleading:  # error-injection: schema metadata names a column that does not exist
        for c in out["columns"]:
            if c["name"] == "unit_price":
                c["name"] = "price"
        out["example_rows"] = [{("price" if k == "unit_price" else k): v for k, v in r.items()} for r in out["example_rows"]]
    return out
