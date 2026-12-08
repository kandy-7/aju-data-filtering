"""Strict validation for LLM-generated data processing plans."""

from __future__ import annotations

import math
from typing import Any, Callable

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from config import ALLOWED_OPERATIONS, MAX_TOP_N

MAX_OPERATIONS_PER_PLAN = 50


class ValidationError(Exception):
    """Raised when an operation plan fails structural or schema validation."""


SchemaMap = dict[str, bool]  # column_name -> is_numeric


def build_schema_map(df: pd.DataFrame) -> SchemaMap:
    """Create a mapping of column names to whether each column is numeric."""
    return {
        str(col): bool(is_numeric_dtype(df[col]) and not is_bool_dtype(df[col]))
        for col in df.columns
    }


def _is_finite_number(value: Any) -> bool:
    """Return True if value is a finite int or float (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _require_column(op: dict[str, Any], key: str, schema: SchemaMap, step_idx: int) -> str:
    """Validate that a required column field exists in the current schema."""
    col = op.get(key)
    if not isinstance(col, str) or not col.strip():
        raise ValidationError(f"Step {step_idx} ({op['type']}): missing required '{key}' column name.")
    if col not in schema:
        available = ", ".join(schema.keys())
        raise ValidationError(
            f"Step {step_idx} ({op['type']}): column '{col}' does not exist. "
            f"Available columns: {available}"
        )
    return col


def _require_numeric_column(op: dict[str, Any], key: str, schema: SchemaMap, step_idx: int) -> str:
    """Validate that a column exists and has a numeric data type."""
    col = _require_column(op, key, schema, step_idx)
    if not schema[col]:
        raise ValidationError(
            f"Step {step_idx} ({op['type']}): column '{col}' is not numeric and cannot be used for this operation."
        )
    return col


def _check_allowed_keys(op: dict[str, Any], allowed_keys: set[str], step_idx: int) -> None:
    """Reject unexpected keys in an operation object."""
    extra = set(op.keys()) - allowed_keys
    if extra:
        raise ValidationError(
            f"Step {step_idx} ({op['type']}): unexpected parameter(s) {', '.join(sorted(extra))}."
        )


def _validate_remove_duplicates(
    op: dict[str, Any], schema: SchemaMap, step_idx: int
) -> tuple[dict[str, Any], SchemaMap]:
    _check_allowed_keys(op, {"type", "subset"}, step_idx)
    subset = op.get("subset")
    normalized: dict[str, Any] = {"type": "remove_duplicates"}
    if subset is not None:
        if not isinstance(subset, list) or not subset:
            raise ValidationError(f"Step {step_idx} (remove_duplicates): 'subset' must be a non-empty list of columns.")
        for col in subset:
            if not isinstance(col, str) or col not in schema:
                raise ValidationError(
                    f"Step {step_idx} (remove_duplicates): subset column '{col}' does not exist."
                )
        normalized["subset"] = list(dict.fromkeys(subset))
    return normalized, schema


def _validate_drop_missing(
    op: dict[str, Any], schema: SchemaMap, step_idx: int
) -> tuple[dict[str, Any], SchemaMap]:
    _check_allowed_keys(op, {"type", "column"}, step_idx)
    normalized: dict[str, Any] = {"type": "drop_missing"}
    if op.get("column") is not None:
        normalized["column"] = _require_column(op, "column", schema, step_idx)
    return normalized, schema


def _validate_fill_numeric(
    op: dict[str, Any], schema: SchemaMap, step_idx: int
) -> tuple[dict[str, Any], SchemaMap]:
    _check_allowed_keys(op, {"type", "column"}, step_idx)
    col = _require_numeric_column(op, "column", schema, step_idx)
    return {"type": op["type"], "column": col}, schema


def _validate_fill_mode(
    op: dict[str, Any], schema: SchemaMap, step_idx: int
) -> tuple[dict[str, Any], SchemaMap]:
    _check_allowed_keys(op, {"type", "column"}, step_idx)
    col = _require_column(op, "column", schema, step_idx)
    return {"type": "fill_missing_mode", "column": col}, schema


def _validate_numeric_filter(
    op: dict[str, Any], schema: SchemaMap, step_idx: int
) -> tuple[dict[str, Any], SchemaMap]:
    _check_allowed_keys(op, {"type", "column", "value"}, step_idx)
    col = _require_numeric_column(op, "column", schema, step_idx)
    value = op.get("value")
    if not _is_finite_number(value):
        raise ValidationError(
            f"Step {step_idx} ({op['type']}): 'value' must be a finite numeric value, got {value!r}."
        )
    return {"type": op["type"], "column": col, "value": float(value)}, schema


def _validate_filter_equals(
    op: dict[str, Any], schema: SchemaMap, step_idx: int
) -> tuple[dict[str, Any], SchemaMap]:
    _check_allowed_keys(op, {"type", "column", "value"}, step_idx)
    col = _require_column(op, "column", schema, step_idx)
    if "value" not in op or op["value"] is None or isinstance(op["value"], (dict, list)):
        raise ValidationError(
            f"Step {step_idx} (filter_equals): 'value' must be a scalar string, number, or boolean."
        )
    value = op["value"]
    if schema[col]:
        if isinstance(value, bool):
            raise ValidationError(
                f"Step {step_idx} (filter_equals): numeric column '{col}' requires a numeric 'value'."
            )
        try:
            numeric_val = float(value)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"Step {step_idx} (filter_equals): numeric column '{col}' requires a numeric 'value', got {value!r}."
            ) from exc
        if not math.isfinite(numeric_val):
            raise ValidationError(f"Step {step_idx} (filter_equals): 'value' must be finite.")
        value = numeric_val
    return {"type": "filter_equals", "column": col, "value": value}, schema


def _validate_sort(
    op: dict[str, Any], schema: SchemaMap, step_idx: int
) -> tuple[dict[str, Any], SchemaMap]:
    _check_allowed_keys(op, {"type", "column", "ascending"}, step_idx)
    col = _require_column(op, "column", schema, step_idx)
    ascending = op.get("ascending", True)
    if not isinstance(ascending, bool):
        raise ValidationError(
            f"Step {step_idx} (sort): 'ascending' must be a boolean, got {ascending!r}."
        )
    return {"type": "sort", "column": col, "ascending": ascending}, schema


def _validate_group_by(
    op: dict[str, Any], schema: SchemaMap, step_idx: int
) -> tuple[dict[str, Any], SchemaMap]:
    _check_allowed_keys(op, {"type", "group_column", "value_column"}, step_idx)
    group_col = _require_column(op, "group_column", schema, step_idx)
    value_col = _require_numeric_column(op, "value_column", schema, step_idx)
    if group_col == value_col:
        raise ValidationError(
            f"Step {step_idx} ({op['type']}): 'group_column' and 'value_column' must be different columns."
        )
    next_schema: SchemaMap = {group_col: schema[group_col], value_col: True}
    return {
        "type": op["type"],
        "group_column": group_col,
        "value_column": value_col,
    }, next_schema


def _validate_top_n(
    op: dict[str, Any], schema: SchemaMap, step_idx: int
) -> tuple[dict[str, Any], SchemaMap]:
    _check_allowed_keys(op, {"type", "column", "n"}, step_idx)
    col = _require_numeric_column(op, "column", schema, step_idx)
    n = op.get("n")
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValidationError(f"Step {step_idx} (top_n): 'n' must be an integer, got {n!r}.")
    if n < 1 or n > MAX_TOP_N:
        raise ValidationError(
            f"Step {step_idx} (top_n): 'n' must be between 1 and {MAX_TOP_N}, got {n}."
        )
    return {"type": "top_n", "column": col, "n": n}, schema


def _validate_select_columns(
    op: dict[str, Any], schema: SchemaMap, step_idx: int
) -> tuple[dict[str, Any], SchemaMap]:
    _check_allowed_keys(op, {"type", "columns"}, step_idx)
    columns = op.get("columns")
    if not isinstance(columns, list) or not columns:
        raise ValidationError(
            f"Step {step_idx} (select_columns): 'columns' must be a non-empty list of column names."
        )
    deduped: list[str] = []
    for col in columns:
        if not isinstance(col, str) or col not in schema:
            raise ValidationError(
                f"Step {step_idx} (select_columns): column '{col}' does not exist."
            )
        if col not in deduped:
            deduped.append(col)
    next_schema = {col: schema[col] for col in deduped}
    return {"type": "select_columns", "columns": deduped}, next_schema


def _validate_rename_columns(
    op: dict[str, Any], schema: SchemaMap, step_idx: int
) -> tuple[dict[str, Any], SchemaMap]:
    _check_allowed_keys(op, {"type", "mapping"}, step_idx)
    mapping = op.get("mapping")
    if not isinstance(mapping, dict) or not mapping:
        raise ValidationError(
            f"Step {step_idx} (rename_columns): 'mapping' must be a non-empty object of old->new column names."
        )
    cleaned_mapping: dict[str, str] = {}
    for old_col, new_col in mapping.items():
        if not isinstance(old_col, str) or old_col not in schema:
            raise ValidationError(
                f"Step {step_idx} (rename_columns): source column '{old_col}' does not exist."
            )
        if not isinstance(new_col, str) or not new_col.strip():
            raise ValidationError(
                f"Step {step_idx} (rename_columns): new column name for '{old_col}' must be a non-empty string."
            )
        cleaned_mapping[old_col] = new_col.strip()

    resulting_names = [cleaned_mapping.get(col, col) for col in schema]
    if len(resulting_names) != len(set(resulting_names)):
        raise ValidationError(
            f"Step {step_idx} (rename_columns): renaming produces duplicate column names."
        )
    next_schema = {cleaned_mapping.get(col, col): is_num for col, is_num in schema.items()}
    return {"type": "rename_columns", "mapping": cleaned_mapping}, next_schema


ValidatorFn = Callable[[dict[str, Any], SchemaMap, int], tuple[dict[str, Any], SchemaMap]]

OPERATION_VALIDATORS: dict[str, ValidatorFn] = {
    "remove_duplicates": _validate_remove_duplicates,
    "drop_missing": _validate_drop_missing,
    "fill_missing_mean": _validate_fill_numeric,
    "fill_missing_median": _validate_fill_numeric,
    "fill_missing_mode": _validate_fill_mode,
    "filter_greater_than": _validate_numeric_filter,
    "filter_less_than": _validate_numeric_filter,
    "filter_equals": _validate_filter_equals,
    "sort": _validate_sort,
    "group_by_sum": _validate_group_by,
    "group_by_mean": _validate_group_by,
    "top_n": _validate_top_n,
    "select_columns": _validate_select_columns,
    "rename_columns": _validate_rename_columns,
}


def validate_plan(plan: Any, df: pd.DataFrame) -> list[dict[str, Any]]:
    """Validate an operation plan against the DataFrame and return normalized operations."""
    if df is None or df.empty or len(df.columns) == 0:
        raise ValidationError("Cannot validate operations on an empty dataset.")

    if not isinstance(plan, dict):
        raise ValidationError("Operation plan must be a JSON object.")

    unsupported_reason = plan.get("unsupported_reason")
    operations = plan.get("operations")

    if isinstance(unsupported_reason, str) and unsupported_reason.strip() and not operations:
        raise ValidationError(f"Unsupported instruction: {unsupported_reason.strip()}")

    if not isinstance(operations, list):
        raise ValidationError("Operation plan must contain an 'operations' list.")

    if not operations:
        raise ValidationError(
            "No valid operations were generated for your instruction. "
            "Try rephrasing using supported operations."
        )

    if len(operations) > MAX_OPERATIONS_PER_PLAN:
        raise ValidationError(
            f"Operation plan exceeds the maximum allowed {MAX_OPERATIONS_PER_PLAN} steps."
        )

    current_schema = build_schema_map(df)
    normalized_ops: list[dict[str, Any]] = []

    for idx, op in enumerate(operations, start=1):
        if not isinstance(op, dict):
            raise ValidationError(f"Step {idx}: each operation must be a JSON object.")
        op_type = op.get("type")
        if not isinstance(op_type, str) or op_type not in ALLOWED_OPERATIONS:
            raise ValidationError(
                f"Step {idx}: unsupported operation type '{op_type}'. "
                f"Allowed operations: {', '.join(ALLOWED_OPERATIONS)}"
            )
        validator = OPERATION_VALIDATORS[op_type]
        normalized_op, current_schema = validator(op, current_schema, idx)
        normalized_ops.append(normalized_op)

    return normalized_ops
