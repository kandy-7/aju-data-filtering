"""Safe Pandas execution engine for validated DataMate AI operation plans."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from engine.validator import ValidationError, validate_plan


class ProcessorError(Exception):
    """Raised when executing a validated operation fails at runtime."""


@dataclass
class StepLog:
    """Record of a single executed operation."""

    step_number: int
    operation: dict[str, Any]
    description: str
    rows_before: int
    rows_after: int
    missing_before: int
    missing_after: int


@dataclass
class ExecutionResult:
    """Complete result and metrics from executing an operation plan."""

    processed_df: pd.DataFrame
    original_rows: int
    processed_rows: int
    original_columns: int
    processed_columns: int
    duplicates_removed: int
    missing_before: int
    missing_after: int
    operations_executed: list[dict[str, Any]] = field(default_factory=list)
    step_logs: list[StepLog] = field(default_factory=list)


def _exec_remove_duplicates(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, str, int]:
    subset = op.get("subset")
    before = len(df)
    result = df.drop_duplicates(subset=subset).reset_index(drop=True)
    removed = before - len(result)
    scope = f" on columns {subset}" if subset else ""
    return result, f"Removed {removed} duplicate row(s){scope}.", removed


def _exec_drop_missing(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, str, int]:
    col = op.get("column")
    before = len(df)
    if col:
        result = df.dropna(subset=[col]).reset_index(drop=True)
        desc = f"Dropped {before - len(result)} row(s) with missing '{col}'."
    else:
        result = df.dropna().reset_index(drop=True)
        desc = f"Dropped {before - len(result)} row(s) containing missing values."
    return result, desc, 0


def _exec_fill_missing_mean(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, str, int]:
    col = op["column"]
    mean_val = df[col].mean()
    if pd.isna(mean_val):
        raise ProcessorError(f"Cannot compute mean for '{col}' because all values are missing.")
    missing_count = int(df[col].isna().sum())
    result = df.copy()
    result[col] = result[col].fillna(mean_val)
    return result, f"Filled {missing_count} missing value(s) in '{col}' with mean ({mean_val:.4g}).", 0


def _exec_fill_missing_median(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, str, int]:
    col = op["column"]
    median_val = df[col].median()
    if pd.isna(median_val):
        raise ProcessorError(f"Cannot compute median for '{col}' because all values are missing.")
    missing_count = int(df[col].isna().sum())
    result = df.copy()
    result[col] = result[col].fillna(median_val)
    return result, f"Filled {missing_count} missing value(s) in '{col}' with median ({median_val:.4g}).", 0


def _exec_fill_missing_mode(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, str, int]:
    col = op["column"]
    modes = df[col].mode(dropna=True)
    if modes.empty:
        raise ProcessorError(f"Cannot compute mode for '{col}' because all values are missing.")
    mode_val = modes.iloc[0]
    missing_count = int(df[col].isna().sum())
    result = df.copy()
    result[col] = result[col].fillna(mode_val)
    return result, f"Filled {missing_count} missing value(s) in '{col}' with mode ({mode_val!r}).", 0


def _exec_filter_greater_than(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, str, int]:
    col = op["column"]
    value = op["value"]
    result = df[df[col] > value].reset_index(drop=True)
    return result, f"Filtered rows where '{col}' > {value:g} ({len(result)} row(s) kept).", 0


def _exec_filter_less_than(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, str, int]:
    col = op["column"]
    value = op["value"]
    result = df[df[col] < value].reset_index(drop=True)
    return result, f"Filtered rows where '{col}' < {value:g} ({len(result)} row(s) kept).", 0


def _exec_filter_equals(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, str, int]:
    col = op["column"]
    value = op["value"]
    result = df[df[col] == value].reset_index(drop=True)
    return result, f"Filtered rows where '{col}' == {value!r} ({len(result)} row(s) kept).", 0


def _exec_sort(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, str, int]:
    col = op["column"]
    ascending = op.get("ascending", True)
    result = df.sort_values(by=col, ascending=ascending).reset_index(drop=True)
    order_label = "ascending" if ascending else "descending"
    return result, f"Sorted rows by '{col}' in {order_label} order.", 0


def _exec_group_by_sum(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, str, int]:
    group_col = op["group_column"]
    value_col = op["value_column"]
    result = df.groupby(group_col, as_index=False)[value_col].sum()
    return result, f"Grouped by '{group_col}' and summed '{value_col}' ({len(result)} group(s)).", 0


def _exec_group_by_mean(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, str, int]:
    group_col = op["group_column"]
    value_col = op["value_column"]
    result = df.groupby(group_col, as_index=False)[value_col].mean()
    return result, f"Grouped by '{group_col}' and averaged '{value_col}' ({len(result)} group(s)).", 0


def _exec_top_n(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, str, int]:
    col = op["column"]
    n = op["n"]
    result = df.sort_values(by=col, ascending=False).head(n).reset_index(drop=True)
    return result, f"Selected top {n} row(s) by '{col}' (returned {len(result)} row(s)).", 0


def _exec_select_columns(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, str, int]:
    columns = op["columns"]
    result = df[columns].copy()
    return result, f"Selected {len(columns)} column(s): {', '.join(columns)}.", 0


def _exec_rename_columns(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, str, int]:
    mapping = op["mapping"]
    result = df.rename(columns=mapping).copy()
    renamed_pairs = ", ".join(f"'{k}' -> '{v}'" for k, v in mapping.items())
    return result, f"Renamed column(s): {renamed_pairs}.", 0


ExecutorFn = Callable[[pd.DataFrame, dict[str, Any]], tuple[pd.DataFrame, str, int]]

OPERATION_EXECUTORS: dict[str, ExecutorFn] = {
    "remove_duplicates": _exec_remove_duplicates,
    "drop_missing": _exec_drop_missing,
    "fill_missing_mean": _exec_fill_missing_mean,
    "fill_missing_median": _exec_fill_missing_median,
    "fill_missing_mode": _exec_fill_missing_mode,
    "filter_greater_than": _exec_filter_greater_than,
    "filter_less_than": _exec_filter_less_than,
    "filter_equals": _exec_filter_equals,
    "sort": _exec_sort,
    "group_by_sum": _exec_group_by_sum,
    "group_by_mean": _exec_group_by_mean,
    "top_n": _exec_top_n,
    "select_columns": _exec_select_columns,
    "rename_columns": _exec_rename_columns,
}


def execute_operations(
    df: pd.DataFrame,
    operations: list[dict[str, Any]],
) -> ExecutionResult:
    """Validate and safely execute allowlisted operations on a copy of df."""
    if df is None or df.empty:
        raise ProcessorError("Cannot process an empty dataset.")

    try:
        validated_ops = validate_plan({"operations": operations}, df)
    except ValidationError as exc:
        raise ProcessorError(str(exc)) from exc

    working_df = df.copy(deep=True)
    original_rows = len(df)
    original_columns = len(df.columns)
    missing_before_total = int(df.isna().sum().sum())
    duplicates_removed_total = 0

    executed_ops: list[dict[str, Any]] = []
    step_logs: list[StepLog] = []

    for idx, op in enumerate(validated_ops, start=1):
        op_type = op["type"]
        executor = OPERATION_EXECUTORS[op_type]
        rows_before = len(working_df)
        step_missing_before = int(working_df.isna().sum().sum())

        working_df, description, dup_removed = executor(working_df, op)
        duplicates_removed_total += dup_removed

        rows_after = len(working_df)
        step_missing_after = int(working_df.isna().sum().sum())
        executed_ops.append(op)
        step_logs.append(
            StepLog(
                step_number=idx,
                operation=op,
                description=description,
                rows_before=rows_before,
                rows_after=rows_after,
                missing_before=step_missing_before,
                missing_after=step_missing_after,
            )
        )

    return ExecutionResult(
        processed_df=working_df,
        original_rows=original_rows,
        processed_rows=len(working_df),
        original_columns=original_columns,
        processed_columns=len(working_df.columns),
        duplicates_removed=duplicates_removed_total,
        missing_before=missing_before_total,
        missing_after=int(working_df.isna().sum().sum()),
        operations_executed=executed_ops,
        step_logs=step_logs,
    )
