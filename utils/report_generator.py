"""Report generation utilities for DataMate AI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from engine.processor import ExecutionResult


def build_report_payload(
    filename: str,
    instruction: str,
    result: ExecutionResult,
    model_name: str,
) -> dict[str, Any]:
    """Assemble a structured processing summary dictionary."""
    return {
        "application": "DataMate AI",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_filename": filename,
        "llm_model": model_name,
        "user_instruction": instruction,
        "metrics": {
            "original_row_count": result.original_rows,
            "processed_row_count": result.processed_rows,
            "original_column_count": result.original_columns,
            "processed_column_count": result.processed_columns,
            "duplicate_rows_removed": result.duplicates_removed,
            "missing_values_before": result.missing_before,
            "missing_values_after": result.missing_after,
        },
        "operations_executed": result.operations_executed,
        "step_summaries": [
            {
                "step": log.step_number,
                "type": log.operation.get("type"),
                "description": log.description,
                "rows_before": log.rows_before,
                "rows_after": log.rows_after,
                "missing_before": log.missing_before,
                "missing_after": log.missing_after,
            }
            for log in result.step_logs
        ],
    }


def generate_json_report(
    filename: str,
    instruction: str,
    result: ExecutionResult,
    model_name: str,
) -> str:
    """Serialize the processing summary as formatted JSON."""
    payload = build_report_payload(filename, instruction, result, model_name)
    return json.dumps(payload, indent=2)


def generate_text_report(
    filename: str,
    instruction: str,
    result: ExecutionResult,
    model_name: str,
) -> str:
    """Render the processing summary as a readable plain-text report."""
    payload = build_report_payload(filename, instruction, result, model_name)
    metrics = payload["metrics"]

    lines = [
        "DataMate AI - Processing Summary Report",
        "=" * 42,
        f"Generated (UTC): {payload['generated_at_utc']}",
        f"Dataset:         {filename}",
        f"Model:           {model_name}",
        "",
        "User Instruction:",
        f"  {instruction.strip()}",
        "",
        "Summary Metrics:",
        f"  Original Row Count:      {metrics['original_row_count']}",
        f"  Processed Row Count:     {metrics['processed_row_count']}",
        f"  Original Column Count:   {metrics['original_column_count']}",
        f"  Processed Column Count:  {metrics['processed_column_count']}",
        f"  Duplicate Rows Removed:  {metrics['duplicate_rows_removed']}",
        f"  Missing Values Before:   {metrics['missing_values_before']}",
        f"  Missing Values After:    {metrics['missing_values_after']}",
        "",
        "Operations Executed:",
    ]

    for step in payload["step_summaries"]:
        lines.append(
            f"  {step['step']}. [{step['type']}] {step['description']} "
            f"(rows: {step['rows_before']} -> {step['rows_after']})"
        )

    return "\n".join(lines) + "\n"
