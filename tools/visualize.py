"""Tool 4: generate_chart — bar, line, histogram or scatter from a stored result, saved under results/figures."""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from config import FIGURES_DIR  # noqa: E402
from .common import ResultStore, ToolError  # noqa: E402

CHART_TYPES = {"bar", "line", "histogram", "scatter"}


def generate_chart(store: ResultStore, result_id: str, chart_type: str, x: str | None, y: str | None,
                   title: str = "", run_id: str = "run", out_dir: Path | None = None) -> dict:
    item = store.get(result_id)
    df = item.df
    if chart_type not in CHART_TYPES:
        raise ToolError("INVALID_CHART_TYPE", f"chart_type '{chart_type}' is not supported.", hint=f"Use one of {sorted(CHART_TYPES)}.")
    if len(df) == 0:
        raise ToolError("EMPTY_RESULT", "Cannot chart an empty result.")
    if len(df) > 500:
        raise ToolError("RESULT_TOO_LARGE", f"Result has {len(df)} rows; aggregate or limit it to at most 500 before charting.")
    for c in (x, y):
        if c is not None and c not in df.columns:
            raise ToolError("INVALID_COLUMN", f"Column '{c}' is not in result {result_id}.", hint=f"Columns: {list(df.columns)}")
    out_dir = out_dir or FIGURES_DIR / "agent"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", f"{run_id}_{result_id}_{chart_type}")
    path = out_dir / f"{safe}.png"
    fig, ax = plt.subplots(figsize=(7, 4))
    if chart_type == "histogram":
        col = y or x
        if col is None:
            raise ToolError("MISSING_ARGUMENT", "histogram needs x (the numeric column).")
        ax.hist(pd.to_numeric(df[col], errors="coerce").dropna(), bins=20)
        ax.set_xlabel(col)
    else:
        if x is None or y is None:
            raise ToolError("MISSING_ARGUMENT", f"{chart_type} chart needs both x and y.")
        yv = pd.to_numeric(df[y], errors="coerce")
        if chart_type == "bar":
            ax.bar(df[x].astype(str), yv)
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        elif chart_type == "line":
            ax.plot(df[x].astype(str), yv, marker="o")
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        else:
            ax.scatter(pd.to_numeric(df[x], errors="coerce"), yv)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
    ax.set_title(title or f"{chart_type} of {result_id}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return {"chart_path": str(path), "chart_type": chart_type, "rows_plotted": int(len(df)), "x": x, "y": y}
