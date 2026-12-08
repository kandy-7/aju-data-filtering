"""Predefined 5-case accuracy testing suite comparing DataMate AI processor against independent Pandas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from config import SAMPLE_DATASET_PATH
from engine.processor import execute_operations
from utils.dataset_utils import load_local_dataset


@dataclass
class AccuracyTestResult:
    """Outcome for a single accuracy benchmark test case."""

    name: str
    description: str
    status: str  # "PASS", "FAIL", or "NOT APPLICABLE"
    reason: str
    expected_rows: int | None = None
    actual_rows: int | None = None


def _is_numeric_col(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns and bool(is_numeric_dtype(df[col]) and not is_bool_dtype(df[col]))


def _frames_match(actual: pd.DataFrame, expected: pd.DataFrame) -> tuple[bool, str]:
    try:
        pd.testing.assert_frame_equal(
            actual.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False,
            rtol=1e-5,
            atol=1e-8,
        )
        return True, "Actual output matches independent Pandas reference."
    except AssertionError as exc:
        return False, f"Mismatch between processor output and expected Pandas output: {exc}"


def run_accuracy_suite(df: pd.DataFrame) -> dict[str, Any]:
    """Run the 5 predefined accuracy tests on the provided DataFrame."""
    results: list[AccuracyTestResult] = []

    # 1. Duplicate removal
    if df is None or df.empty:
        results.append(
            AccuracyTestResult(
                name="1. Duplicate Removal",
                description="Remove duplicate rows across the dataset.",
                status="NOT APPLICABLE",
                reason="Dataset is empty.",
            )
        )
    else:
        try:
            expected_1 = df.drop_duplicates().reset_index(drop=True)
            actual_1 = execute_operations(df, [{"type": "remove_duplicates"}]).processed_df
            passed, reason = _frames_match(actual_1, expected_1)
            results.append(
                AccuracyTestResult(
                    name="1. Duplicate Removal",
                    description="Remove duplicate rows across the dataset.",
                    status="PASS" if passed else "FAIL",
                    reason=reason,
                    expected_rows=len(expected_1),
                    actual_rows=len(actual_1),
                )
            )
        except Exception as exc:
            results.append(
                AccuracyTestResult(
                    name="1. Duplicate Removal",
                    description="Remove duplicate rows across the dataset.",
                    status="FAIL",
                    reason=f"Execution error: {exc}",
                )
            )

    # 2. Missing-value handling
    if "Customer Name" not in df.columns:
        results.append(
            AccuracyTestResult(
                name="2. Missing-Value Handling",
                description="Drop rows where 'Customer Name' is missing.",
                status="NOT APPLICABLE",
                reason="Required column 'Customer Name' is not present in the uploaded dataset.",
            )
        )
    else:
        try:
            expected_2 = df.dropna(subset=["Customer Name"]).reset_index(drop=True)
            actual_2 = execute_operations(
                df, [{"type": "drop_missing", "column": "Customer Name"}]
            ).processed_df
            passed, reason = _frames_match(actual_2, expected_2)
            results.append(
                AccuracyTestResult(
                    name="2. Missing-Value Handling",
                    description="Drop rows where 'Customer Name' is missing.",
                    status="PASS" if passed else "FAIL",
                    reason=reason,
                    expected_rows=len(expected_2),
                    actual_rows=len(actual_2),
                )
            )
        except Exception as exc:
            results.append(
                AccuracyTestResult(
                    name="2. Missing-Value Handling",
                    description="Drop rows where 'Customer Name' is missing.",
                    status="FAIL",
                    reason=f"Execution error: {exc}",
                )
            )

    # 3. Grouped sales aggregation
    if "Region" not in df.columns or not _is_numeric_col(df, "Sales"):
        missing_parts = []
        if "Region" not in df.columns:
            missing_parts.append("column 'Region' is missing")
        if "Sales" not in df.columns:
            missing_parts.append("column 'Sales' is missing")
        elif not _is_numeric_col(df, "Sales"):
            missing_parts.append("column 'Sales' is not numeric")
        results.append(
            AccuracyTestResult(
                name="3. Grouped Sales Aggregation",
                description="Calculate total 'Sales' grouped by 'Region'.",
                status="NOT APPLICABLE",
                reason="Cannot run test because " + " and ".join(missing_parts) + ".",
            )
        )
    else:
        try:
            expected_3 = df.groupby("Region", as_index=False)["Sales"].sum()
            actual_3 = execute_operations(
                df,
                [{"type": "group_by_sum", "group_column": "Region", "value_column": "Sales"}],
            ).processed_df
            passed, reason = _frames_match(actual_3, expected_3)
            results.append(
                AccuracyTestResult(
                    name="3. Grouped Sales Aggregation",
                    description="Calculate total 'Sales' grouped by 'Region'.",
                    status="PASS" if passed else "FAIL",
                    reason=reason,
                    expected_rows=len(expected_3),
                    actual_rows=len(actual_3),
                )
            )
        except Exception as exc:
            results.append(
                AccuracyTestResult(
                    name="3. Grouped Sales Aggregation",
                    description="Calculate total 'Sales' grouped by 'Region'.",
                    status="FAIL",
                    reason=f"Execution error: {exc}",
                )
            )

    # 4. Top five products
    if "Product Name" not in df.columns or not _is_numeric_col(df, "Sales"):
        missing_parts = []
        if "Product Name" not in df.columns:
            missing_parts.append("column 'Product Name' is missing")
        if "Sales" not in df.columns:
            missing_parts.append("column 'Sales' is missing")
        elif not _is_numeric_col(df, "Sales"):
            missing_parts.append("column 'Sales' is not numeric")
        results.append(
            AccuracyTestResult(
                name="4. Top Five Products",
                description="Aggregate 'Sales' by 'Product Name' and select top 5 products.",
                status="NOT APPLICABLE",
                reason="Cannot run test because " + " and ".join(missing_parts) + ".",
            )
        )
    else:
        try:
            expected_4 = (
                df.groupby("Product Name", as_index=False)["Sales"]
                .sum()
                .sort_values(by="Sales", ascending=False)
                .head(5)
                .reset_index(drop=True)
            )
            actual_4 = execute_operations(
                df,
                [
                    {
                        "type": "group_by_sum",
                        "group_column": "Product Name",
                        "value_column": "Sales",
                    },
                    {"type": "top_n", "column": "Sales", "n": 5},
                ],
            ).processed_df
            passed, reason = _frames_match(actual_4, expected_4)
            results.append(
                AccuracyTestResult(
                    name="4. Top Five Products",
                    description="Aggregate 'Sales' by 'Product Name' and select top 5 products.",
                    status="PASS" if passed else "FAIL",
                    reason=reason,
                    expected_rows=len(expected_4),
                    actual_rows=len(actual_4),
                )
            )
        except Exception as exc:
            results.append(
                AccuracyTestResult(
                    name="4. Top Five Products",
                    description="Aggregate 'Sales' by 'Product Name' and select top 5 products.",
                    status="FAIL",
                    reason=f"Execution error: {exc}",
                )
            )

    # 5. Numerical filtering
    if not _is_numeric_col(df, "Sales"):
        reason = (
            "Required column 'Sales' is missing from the uploaded dataset."
            if "Sales" not in df.columns
            else "Column 'Sales' is not numeric."
        )
        results.append(
            AccuracyTestResult(
                name="5. Numerical Filtering",
                description="Filter rows where 'Sales' > 5000.",
                status="NOT APPLICABLE",
                reason=reason,
            )
        )
    else:
        try:
            expected_5 = df[df["Sales"] > 5000].reset_index(drop=True)
            actual_5 = execute_operations(
                df,
                [{"type": "filter_greater_than", "column": "Sales", "value": 5000}],
            ).processed_df
            passed, reason = _frames_match(actual_5, expected_5)
            results.append(
                AccuracyTestResult(
                    name="5. Numerical Filtering",
                    description="Filter rows where 'Sales' > 5000.",
                    status="PASS" if passed else "FAIL",
                    reason=reason,
                    expected_rows=len(expected_5),
                    actual_rows=len(actual_5),
                )
            )
        except Exception as exc:
            results.append(
                AccuracyTestResult(
                    name="5. Numerical Filtering",
                    description="Filter rows where 'Sales' > 5000.",
                    status="FAIL",
                    reason=f"Execution error: {exc}",
                )
            )

    total_tasks = len(results)
    passed_tasks = sum(1 for r in results if r.status == "PASS")
    failed_tasks = sum(1 for r in results if r.status == "FAIL")
    na_tasks = sum(1 for r in results if r.status == "NOT APPLICABLE")
    applicable_tasks = passed_tasks + failed_tasks

    success_rate_total = (passed_tasks / total_tasks) * 100.0 if total_tasks else 0.0
    success_rate_applicable = (
        (passed_tasks / applicable_tasks) * 100.0 if applicable_tasks else None
    )

    return {
        "results": results,
        "total_tasks": total_tasks,
        "applicable_tasks": applicable_tasks,
        "passed_tasks": passed_tasks,
        "failed_tasks": failed_tasks,
        "not_applicable_tasks": na_tasks,
        "task_success_rate": round(success_rate_total, 2),
        "applicable_success_rate": (
            round(success_rate_applicable, 2) if success_rate_applicable is not None else None
        ),
    }


def test_accuracy_on_sample_dataset() -> None:
    """Verify the 5 predefined accuracy tests pass on the sample Superstore dataset."""
    df = load_local_dataset(SAMPLE_DATASET_PATH)
    summary = run_accuracy_suite(df)
    assert summary["total_tasks"] == 5
    assert summary["applicable_tasks"] == 5
    assert summary["failed_tasks"] == 0, [r for r in summary["results"] if r.status == "FAIL"]
    assert summary["passed_tasks"] == 5


def test_accuracy_handles_missing_columns_as_not_applicable() -> None:
    """Verify missing required columns are marked NOT APPLICABLE instead of fabricated."""
    df = pd.DataFrame({"Order ID": [1, 2, 2], "Amount": [10, 20, 20]})
    summary = run_accuracy_suite(df)
    statuses = {r.name: r.status for r in summary["results"]}
    assert statuses["1. Duplicate Removal"] == "PASS"
    assert statuses["2. Missing-Value Handling"] == "NOT APPLICABLE"
    assert statuses["3. Grouped Sales Aggregation"] == "NOT APPLICABLE"
    assert statuses["4. Top Five Products"] == "NOT APPLICABLE"
    assert statuses["5. Numerical Filtering"] == "NOT APPLICABLE"
    assert summary["task_success_rate"] == 20.0
