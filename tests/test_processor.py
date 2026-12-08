"""Unit tests covering all 14 allowlisted Pandas operations in the safe processor."""

from __future__ import annotations

import pandas as pd
import pytest

from engine.processor import ProcessorError, execute_operations


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Customer Name": ["Alice", "Bob", None, "Alice", "Charlie"],
            "Region": ["East", "West", "West", "East", None],
            "Product Name": ["Chair", "Desk", "Lamp", "Chair", "Desk"],
            "Sales": [100.0, 6000.0, None, 100.0, 2500.0],
            "Profit": [20.0, 900.0, 50.0, 20.0, -100.0],
        }
    )


def test_preserves_original_dataframe(sample_df: pd.DataFrame) -> None:
    original_copy = sample_df.copy(deep=True)
    result = execute_operations(sample_df, [{"type": "remove_duplicates"}])
    pd.testing.assert_frame_equal(sample_df, original_copy)
    assert result.duplicates_removed == 1
    assert result.original_rows == 5
    assert result.processed_rows == 4


def test_drop_missing_column(sample_df: pd.DataFrame) -> None:
    result = execute_operations(sample_df, [{"type": "drop_missing", "column": "Customer Name"}])
    assert result.processed_rows == 4
    assert result.processed_df["Customer Name"].isna().sum() == 0


def test_fill_missing_mean_median_mode(sample_df: pd.DataFrame) -> None:
    res_mean = execute_operations(sample_df, [{"type": "fill_missing_mean", "column": "Sales"}])
    assert res_mean.processed_df["Sales"].isna().sum() == 0
    assert res_mean.processed_df.loc[2, "Sales"] == pytest.approx((100 + 6000 + 100 + 2500) / 4)

    res_median = execute_operations(sample_df, [{"type": "fill_missing_median", "column": "Sales"}])
    assert res_median.processed_df["Sales"].isna().sum() == 0
    assert res_median.processed_df.loc[2, "Sales"] == pytest.approx(1300.0)

    res_mode = execute_operations(sample_df, [{"type": "fill_missing_mode", "column": "Region"}])
    assert res_mode.processed_df["Region"].isna().sum() == 0
    assert res_mode.processed_df.loc[4, "Region"] in ("East", "West")


def test_filters_and_sort(sample_df: pd.DataFrame) -> None:
    res_gt = execute_operations(sample_df, [{"type": "filter_greater_than", "column": "Sales", "value": 5000}])
    assert list(res_gt.processed_df["Customer Name"]) == ["Bob"]

    res_lt = execute_operations(sample_df, [{"type": "filter_less_than", "column": "Profit", "value": 0}])
    assert list(res_lt.processed_df["Customer Name"]) == ["Charlie"]

    res_eq = execute_operations(sample_df, [{"type": "filter_equals", "column": "Region", "value": "West"}])
    assert len(res_eq.processed_df) == 2

    res_sort = execute_operations(sample_df, [{"type": "sort", "column": "Profit", "ascending": False}])
    assert res_sort.processed_df.iloc[0]["Profit"] == 900.0
    assert res_sort.processed_df.iloc[-1]["Profit"] == -100.0


def test_groupby_sum_mean_and_top_n(sample_df: pd.DataFrame) -> None:
    res_sum = execute_operations(
        sample_df,
        [
            {"type": "remove_duplicates"},
            {"type": "group_by_sum", "group_column": "Product Name", "value_column": "Sales"},
            {"type": "top_n", "column": "Sales", "n": 2},
        ],
    )
    assert list(res_sum.processed_df["Product Name"]) == ["Desk", "Chair"]
    assert list(res_sum.processed_df["Sales"]) == [8500.0, 100.0]

    res_mean = execute_operations(
        sample_df,
        [{"type": "group_by_mean", "group_column": "Region", "value_column": "Sales"}],
    )
    east_avg = res_mean.processed_df.loc[res_mean.processed_df["Region"] == "East", "Sales"].iloc[0]
    assert east_avg == pytest.approx(100.0)


def test_select_and_rename_columns(sample_df: pd.DataFrame) -> None:
    result = execute_operations(
        sample_df,
        [
            {"type": "select_columns", "columns": ["Customer Name", "Sales"]},
            {"type": "rename_columns", "mapping": {"Customer Name": "Customer", "Sales": "Revenue"}},
        ],
    )
    assert list(result.processed_df.columns) == ["Customer", "Revenue"]
    assert len(result.operations_executed) == 2
    assert len(result.step_logs) == 2


def test_all_null_column_fill_raises_processor_error() -> None:
    df = pd.DataFrame({"A": [None, None], "B": [1, 2]})
    # Force float dtype so A is numeric
    df["A"] = df["A"].astype("float64")
    with pytest.raises(ProcessorError, match="all values are missing"):
        execute_operations(df, [{"type": "fill_missing_mean", "column": "A"}])
