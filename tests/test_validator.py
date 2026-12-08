"""Unit tests for the DataMate AI operation plan validator."""

from __future__ import annotations

import pandas as pd
import pytest

from engine.validator import ValidationError, validate_plan


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Customer Name": ["Alice", "Bob", "Alice"],
            "Region": ["East", "West", "East"],
            "Product Name": ["Chair", "Desk", "Chair"],
            "Sales": [100.0, 6000.0, 100.0],
            "Profit": [20.0, 800.0, 20.0],
            "Flag": [True, False, True],
        }
    )


def test_valid_multi_step_plan(sample_df: pd.DataFrame) -> None:
    plan = {
        "operations": [
            {"type": "remove_duplicates"},
            {"type": "drop_missing", "column": "Customer Name"},
            {"type": "group_by_sum", "group_column": "Region", "value_column": "Sales"},
            {"type": "top_n", "column": "Sales", "n": 5},
        ]
    }
    normalized = validate_plan(plan, sample_df)
    assert len(normalized) == 4
    assert normalized[2]["type"] == "group_by_sum"
    assert normalized[3]["n"] == 5


def test_rejects_unsupported_operation(sample_df: pd.DataFrame) -> None:
    plan = {"operations": [{"type": "execute_sql", "query": "SELECT * FROM df"}]}
    with pytest.raises(ValidationError, match="unsupported operation type"):
        validate_plan(plan, sample_df)


def test_rejects_missing_column(sample_df: pd.DataFrame) -> None:
    plan = {"operations": [{"type": "drop_missing", "column": "NonExistent"}]}
    with pytest.raises(ValidationError, match="does not exist"):
        validate_plan(plan, sample_df)


def test_rejects_numeric_operation_on_text_column(sample_df: pd.DataFrame) -> None:
    plan = {"operations": [{"type": "filter_greater_than", "column": "Region", "value": 100}]}
    with pytest.raises(ValidationError, match="not numeric"):
        validate_plan(plan, sample_df)


def test_rejects_boolean_column_for_numeric_operation(sample_df: pd.DataFrame) -> None:
    plan = {"operations": [{"type": "fill_missing_mean", "column": "Flag"}]}
    with pytest.raises(ValidationError, match="not numeric"):
        validate_plan(plan, sample_df)


def test_rejects_invalid_top_n_bounds(sample_df: pd.DataFrame) -> None:
    with pytest.raises(ValidationError, match="between 1 and"):
        validate_plan({"operations": [{"type": "top_n", "column": "Sales", "n": 0}]}, sample_df)
    with pytest.raises(ValidationError, match="must be an integer"):
        validate_plan({"operations": [{"type": "top_n", "column": "Sales", "n": True}]}, sample_df)


def test_tracks_schema_across_groupby_and_rename(sample_df: pd.DataFrame) -> None:
    bad_plan = {
        "operations": [
            {"type": "group_by_sum", "group_column": "Region", "value_column": "Sales"},
            {"type": "sort", "column": "Profit", "ascending": False},
        ]
    }
    with pytest.raises(ValidationError, match="Profit"):
        validate_plan(bad_plan, sample_df)

    good_plan = {
        "operations": [
            {"type": "rename_columns", "mapping": {"Sales": "Revenue"}},
            {"type": "sort", "column": "Revenue", "ascending": False},
        ]
    }
    normalized = validate_plan(good_plan, sample_df)
    assert normalized[1]["column"] == "Revenue"


def test_rejects_unsupported_reason_payload(sample_df: pd.DataFrame) -> None:
    plan = {"operations": [], "unsupported_reason": "Pivot tables are not supported."}
    with pytest.raises(ValidationError, match="Pivot tables are not supported"):
        validate_plan(plan, sample_df)


def test_rejects_empty_dataframe() -> None:
    empty_df = pd.DataFrame()
    with pytest.raises(ValidationError, match="empty dataset"):
        validate_plan({"operations": [{"type": "remove_duplicates"}]}, empty_df)
