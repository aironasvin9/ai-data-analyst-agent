import pytest

from tools.common import ResultStore, ToolError, load_dataset
from tools.registry import Toolbox, validate_args
from tools.validate import validate_result


def box(condition="A", task=None):
    return Toolbox(task or {"id": "t", "dataset": "sales", "constraints": {}}, condition, "test")


def test_dataset_is_deterministic():
    from data.generate_dataset import generate
    a, b = generate(2000, 7), generate(2000, 7)
    assert a.equals(b)
    assert not a.equals(generate(2000, 8))


def test_inspect_reports_columns_and_duplicates():
    out = box().call("inspect_dataset", {"dataset_id": "sales"})
    names = [c["name"] for c in out["columns"]]
    assert "unit_price" in names and "order_id" in names
    assert out["duplicate_rows"] > 0
    assert len(out["example_rows"]) == 3


def test_schema_validation_before_dispatch():
    with pytest.raises(ToolError) as e:
        validate_args("run_analysis", {"source": "sales"})
    assert e.value.code == "MISSING_ARGUMENT"
    with pytest.raises(ToolError) as e:
        validate_args("run_analysis", {"source": "sales", "operation": "explode"})
    assert e.value.code == "INVALID_ARGUMENT_VALUE"
    with pytest.raises(ToolError) as e:
        validate_args("run_analysis", {"source": "sales", "operation": "filter", "bogus": 1})
    assert e.value.code == "UNKNOWN_ARGUMENT"
    with pytest.raises(ToolError) as e:
        validate_args("no_such_tool", {})
    assert e.value.code == "UNKNOWN_TOOL"


def test_invalid_column_error_lists_columns():
    b = box()
    with pytest.raises(ToolError) as e:
        b.call("run_analysis", {"source": "sales", "operation": "filter", "column": "price", "operator": ">", "value": 0})
    assert e.value.code == "INVALID_COLUMN" and "unit_price" in e.value.hint


def test_pipeline_revenue_matches_pandas():
    b = box()
    r1 = b.call("run_analysis", {"source": "sales", "operation": "cast", "column": "status", "to": "lowercase"})
    r2 = b.call("run_analysis", {"source": r1["result_id"], "operation": "filter", "column": "status", "operator": "==", "value": "completed"})
    r3 = b.call("run_analysis", {"source": r2["result_id"], "operation": "date_filter", "column": "order_date", "start": "2025-09-01", "end": "2025-09-30"})
    r4 = b.call("run_analysis", {"source": r3["result_id"], "operation": "derive", "new_column": "revenue", "expression": "quantity * unit_price"})
    assert any("non-numeric" in w for w in r4["warnings"])
    r5 = b.call("run_analysis", {"source": r4["result_id"], "operation": "groupby", "by": ["country"],
                                 "aggregations": [{"column": "revenue", "func": "sum", "as": "total"}, {"column": "order_id", "func": "nunique", "as": "orders"}]})
    total = sum(row["total"] for row in r5["data"])
    from evaluation.reference_solutions import solve
    from tests.conftest import load_dev_task
    assert abs(total - solve(load_dev_task("dev-001"))) < 0.01


def test_derive_rejects_unsafe_expressions():
    b = box()
    for expr in ["__import__('os')", "quantity ** 2", "open('x')", "quantity if 1 else 2"]:
        with pytest.raises(ToolError) as e:
            b.call("run_analysis", {"source": "sales", "operation": "derive", "new_column": "x", "expression": expr})
        assert e.value.code == "INVALID_EXPRESSION"


def test_validator_flags_missing_constraints_and_small_groups():
    task = {"id": "t", "dataset": "sales", "constraints": {"date_range": ["2025-01-01", "2025-12-31"], "status_in": ["completed"],
                                                           "group_by": "country", "min_orders_per_group": {"min": 100}}}
    b = box("B", task)
    r1 = b.call("run_analysis", {"source": "sales", "operation": "derive", "new_column": "revenue", "expression": "quantity * unit_price"})
    r2 = b.call("run_analysis", {"source": r1["result_id"], "operation": "groupby", "by": ["country"],
                                 "aggregations": [{"column": "revenue", "func": "mean", "as": "avg"}]})
    out = b.call("validate_result", {"result_id": r2["result_id"], "claimed_answer": "Malta"})
    codes = {i["code"] for i in out["issues"]}
    assert not out["valid"]
    assert {"DATE_RANGE_NOT_APPLIED", "STATUS_FILTER_MISSING", "MIN_ORDER_COUNT_VIOLATION"} <= codes
    below = next(i for i in out["issues"] if i["code"] == "MIN_ORDER_COUNT_VIOLATION")["details"]["groups_below_minimum"]
    assert "Malta" in below


def test_validator_passes_a_correct_pipeline():
    task = {"id": "t", "dataset": "sales", "constraints": {"date_range": ["2025-09-01", "2025-09-30"], "status_in": ["completed"]}}
    b = box("B", task)
    r1 = b.call("run_analysis", {"source": "sales", "operation": "cast", "column": "status", "to": "lowercase"})
    r2 = b.call("run_analysis", {"source": r1["result_id"], "operation": "filter", "column": "status", "operator": "==", "value": "completed"})
    r3 = b.call("run_analysis", {"source": r2["result_id"], "operation": "date_filter", "column": "order_date", "start": "2025-09-01", "end": "2025-09-30"})
    r4 = b.call("run_analysis", {"source": r3["result_id"], "operation": "derive", "new_column": "revenue", "expression": "quantity * unit_price"})
    r5 = b.call("run_analysis", {"source": r4["result_id"], "operation": "groupby", "by": ["status"], "aggregations": [{"column": "revenue", "func": "sum", "as": "total"}]})
    total = r5["data"][0]["total"]
    out = b.call("validate_result", {"result_id": r5["result_id"], "claimed_answer": f"{total:.2f}"})
    assert out["valid"], out


def test_validator_not_available_in_condition_A():
    b = box("A")
    with pytest.raises(ToolError) as e:
        b.call("validate_result", {"result_id": "r1"})
    assert e.value.code == "TOOL_NOT_AVAILABLE"


def test_chart_tool_writes_png(tmp_path):
    b = box()
    r = b.call("run_analysis", {"source": "sales", "operation": "groupby", "by": ["category"], "aggregations": [{"column": "quantity", "func": "sum", "as": "q"}]})
    from tools.visualize import generate_chart
    out = generate_chart(b.store, r["result_id"], "bar", "category", "q", out_dir=tmp_path)
    assert (tmp_path / out["chart_path"].split("/")[-1]).exists()


def test_dataset_is_read_only_copy():
    df = load_dataset("sales")
    df["order_id"] = "x"
    assert (load_dataset("sales")["order_id"] != "x").all()


def test_inspect_reports_date_range():
    from tools.common import ResultStore
    from tools.inspect import inspect_dataset
    out = inspect_dataset(ResultStore(), "sales")
    col = next(c for c in out["columns"] if c["name"] == "order_date")
    assert col["date_range"]["min"] == "2024-10-01" and col["date_range"]["max"] == "2025-12-31"


def test_condition_V_strips_validator_feedback():
    from tools.registry import Toolbox
    from tests.conftest import load_dev_task
    task = load_dev_task("dev-001")
    boxes = {c: Toolbox(task, c, run_id=f"v-{c}") for c in ("B", "V")}
    for box in boxes.values():
        box.call("run_analysis", {"source": "sales", "operation": "derive", "new_column": "revenue", "expression": "quantity * unit_price"})
        box.call("run_analysis", {"source": "r1", "operation": "groupby", "by": [], "aggregations": [{"column": "revenue", "func": "sum", "as": "total"}]})
    full = boxes["B"].call("validate_result", {"result_id": "r2", "claimed_answer": "1"})
    bare = boxes["V"].call("validate_result", {"result_id": "r2", "claimed_answer": "1"})
    assert full["valid"] is False and full["issues"]
    assert bare == {"valid": False}
    desc = next(d for d in boxes["V"].definitions() if d["function"]["name"] == "validate_result")["function"]["description"]
    assert "codes" not in desc and "valid=false" in desc
