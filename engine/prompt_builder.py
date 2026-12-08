"""Prompt construction for converting natural language instructions into structured JSON plans."""

from __future__ import annotations

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


def _describe_column_type(series: pd.Series) -> str:
    """Return a concise, human-readable type label for a DataFrame column."""
    if is_bool_dtype(series):
        return "boolean"
    if is_numeric_dtype(series):
        return "numeric"
    return "text"


def build_schema_summary(df: pd.DataFrame) -> str:
    """Format column names, types, and missing counts for the LLM prompt."""
    lines = []
    for col in df.columns:
        col_type = _describe_column_type(df[col])
        missing = int(df[col].isna().sum())
        lines.append(f'- "{col}" ({col_type}, missing: {missing})')
    return "\n".join(lines)


SYSTEM_PROMPT = """You are DataMate AI, a strict natural-language-to-JSON query planner for tabular datasets.
Your ONLY job is to convert the user's data-processing instruction into a valid JSON object matching the allowlisted operations below.

RULES:
1. Output ONLY a valid JSON object. Do NOT include markdown fences, comments, prose, SQL, or Python code.
2. Use ONLY exact column names from the dataset schema provided by the user. Column names are case-sensitive.
3. Use ONLY the 14 allowlisted operation types listed below:
   - remove_duplicates: {"type": "remove_duplicates"} or {"type": "remove_duplicates", "subset": ["col1"]}
   - drop_missing: {"type": "drop_missing"} or {"type": "drop_missing", "column": "col1"}
   - fill_missing_mean: {"type": "fill_missing_mean", "column": "numeric_col"}
   - fill_missing_median: {"type": "fill_missing_median", "column": "numeric_col"}
   - fill_missing_mode: {"type": "fill_missing_mode", "column": "col1"}
   - filter_greater_than: {"type": "filter_greater_than", "column": "numeric_col", "value": 5000}
   - filter_less_than: {"type": "filter_less_than", "column": "numeric_col", "value": 100}
   - filter_equals: {"type": "filter_equals", "column": "col1", "value": "West"}
   - sort: {"type": "sort", "column": "col1", "ascending": false}
   - group_by_sum: {"type": "group_by_sum", "group_column": "cat_col", "value_column": "numeric_col"}
   - group_by_mean: {"type": "group_by_mean", "group_column": "cat_col", "value_column": "numeric_col"}
   - top_n: {"type": "top_n", "column": "numeric_col", "n": 5}
   - select_columns: {"type": "select_columns", "columns": ["col1", "col2"]}
   - rename_columns: {"type": "rename_columns", "mapping": {"old_name": "new_name"}}
4. Numeric operations (fill_missing_mean, fill_missing_median, filter_greater_than, filter_less_than, group_by_sum, group_by_mean, top_n) MUST only reference numeric columns.
5. Note on sequential schema changes:
   - group_by_sum and group_by_mean output a table with ONLY [group_column, value_column].
   - select_columns outputs a table with ONLY the selected columns.
   - rename_columns renames columns for all subsequent operations.
   - If the user asks for "top N <entity> by <numeric_col>" (for example, "top five products by sales") without an earlier grouping step on that entity, first aggregate with group_by_sum (group_column="<entity_col>", value_column="<numeric_col>"), then apply top_n (column="<numeric_col>", n=N).
   - If a prior group_by step already reduced the columns (e.g., to ["Region", "Sales"]), only reference columns that still exist in that reduced table in later steps.
6. If the user's request is unsupported (e.g., asks for unsupported operations, Python/SQL code, nonexistent columns, or non-tabular tasks), return:
   {"operations": [], "unsupported_reason": "Clear explanation of what cannot be supported."}
7. Otherwise, return:
   {"operations": [ ... ]}
"""


def build_messages(instruction: str, df: pd.DataFrame) -> list[dict[str, str]]:
    """Build chat completion messages containing schema context and user instruction."""
    schema_text = build_schema_summary(df)
    user_content = (
        f"Dataset rows: {len(df)}, columns: {len(df.columns)}\n"
        f"Available columns:\n{schema_text}\n\n"
        f"User instruction:\n{instruction.strip()}\n\n"
        "Respond with JSON only."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
