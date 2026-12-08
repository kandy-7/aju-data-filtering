"""DataMate AI - Natural Language Data Assistant (Streamlit Application)."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from config import ALLOWED_OPERATIONS, SAMPLE_DATASET_PATH, get_groq_api_key, get_groq_model
from engine.groq_client import GroqClientError, generate_operation_plan
from engine.processor import ProcessorError, execute_operations
from engine.prompt_builder import build_messages
from engine.validator import ValidationError, validate_plan
from tests.test_accuracy import run_accuracy_suite
from utils.dataset_utils import (
    DatasetLoadError,
    get_dataset_overview,
    load_local_dataset,
    load_uploaded_dataset,
)
from utils.report_generator import generate_json_report, generate_text_report

st.set_page_config(
    page_title="DataMate AI - Natural Language Data Assistant",
    page_icon="📊",
    layout="wide",
)


EXAMPLE_INSTRUCTIONS = [
    "Remove duplicate records, remove rows with missing customer names, calculate total sales by region, and show the top five products.",
    "Remove duplicate rows and filter records where Sales is greater than 5000.",
    "Calculate average sales by category and sort by Sales in descending order.",
    "Replace missing values in Sales with the column average and find the top five products by sales.",
    "Sort records by Profit in descending order and select Order ID, Customer Name, Sales, and Profit.",
]


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "df": None,
        "dataset_name": None,
        "dataset_signature": None,
        "instruction_text": EXAMPLE_INSTRUCTIONS[0],
        "ai_plan": None,
        "validated_ops": None,
        "execution_result": None,
        "last_error": None,
        "last_error_stage": None,
        "accuracy_summary": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_processing_state() -> None:
    st.session_state["ai_plan"] = None
    st.session_state["validated_ops"] = None
    st.session_state["execution_result"] = None
    st.session_state["last_error"] = None
    st.session_state["last_error_stage"] = None
    st.session_state["accuracy_summary"] = None


def _run_pipeline(df: pd.DataFrame, instruction: str) -> None:
    """Execute LLM planning, strict schema validation, and safe Pandas execution."""
    st.session_state["ai_plan"] = None
    st.session_state["validated_ops"] = None
    st.session_state["execution_result"] = None
    st.session_state["last_error"] = None
    st.session_state["last_error_stage"] = None

    if not instruction.strip():
        st.session_state["last_error"] = "Please enter a natural-language instruction before executing."
        st.session_state["last_error_stage"] = "Input"
        return

    with st.status("Running DataMate AI pipeline...", expanded=True) as status:
        st.write("1. Building schema-aware prompt and contacting Groq API (`openai/gpt-oss-20b`)...")
        messages = build_messages(instruction, df)
        try:
            plan, _raw_text = generate_operation_plan(messages)
        except GroqClientError as exc:
            st.session_state["last_error"] = str(exc)
            st.session_state["last_error_stage"] = "Groq API"
            status.update(label="Groq API request failed", state="error", expanded=True)
            return

        st.session_state["ai_plan"] = plan
        st.write("2. Validating operation types, columns, and numeric constraints...")
        try:
            validated_ops = validate_plan(plan, df)
        except ValidationError as exc:
            st.session_state["last_error"] = str(exc)
            st.session_state["last_error_stage"] = "Validation"
            status.update(label="Plan validation failed", state="error", expanded=True)
            return

        st.session_state["validated_ops"] = validated_ops
        st.write("3. Executing allowlisted Pandas operations on a safe copy...")
        try:
            result = execute_operations(df, validated_ops)
        except ProcessorError as exc:
            st.session_state["last_error"] = str(exc)
            st.session_state["last_error_stage"] = "Execution"
            status.update(label="Pandas execution failed", state="error", expanded=True)
            return

        st.session_state["execution_result"] = result
        status.update(label="Processing completed successfully", state="complete", expanded=False)


def _render_sidebar() -> None:
    with st.sidebar:
        st.header("Configuration")
        api_key = get_groq_api_key()
        model_name = get_groq_model()
        key_configured = bool(api_key and api_key != "your_api_key_here")

        if key_configured:
            st.success("Groq API key: Configured")
        else:
            st.error("Groq API key: Missing or placeholder")
            st.caption("Set `GROQ_API_KEY` in `datamate-ai/.env` to enable LLM planning.")

        st.info(f"Model: `{model_name}`")
        st.caption("Inference runs via Groq API; data processing runs locally with Pandas.")

        with st.expander("Allowlisted Operations (14)", expanded=False):
            for op in ALLOWED_OPERATIONS:
                st.markdown(f"- `{op}`")


def _render_upload_section() -> None:
    st.subheader("1. Dataset Upload")
    col_upload, col_sample = st.columns([3, 1])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload a CSV or Excel dataset",
            type=["csv", "xlsx"],
            help="Upload your dataset (.csv recommended, .xlsx supported via OpenPyXL).",
        )

    with col_sample:
        st.write("")
        st.write("")
        load_sample_clicked = st.button(
            "Load Sample Dataset",
            use_container_width=True,
            help="Load Sample - Superstore.csv from data/sample_dataset.csv",
        )

    if uploaded_file is not None:
        signature = f"upload:{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state["dataset_signature"] != signature:
            try:
                loaded_df, filename = load_uploaded_dataset(uploaded_file)
                st.session_state["df"] = loaded_df
                st.session_state["dataset_name"] = filename
                st.session_state["dataset_signature"] = signature
                _reset_processing_state()
            except DatasetLoadError as exc:
                st.error(f"Dataset Load Error: {exc}")

    if load_sample_clicked:
        try:
            loaded_df = load_local_dataset(SAMPLE_DATASET_PATH)
            st.session_state["df"] = loaded_df
            st.session_state["dataset_name"] = SAMPLE_DATASET_PATH.name
            st.session_state["dataset_signature"] = f"sample:{SAMPLE_DATASET_PATH.name}"
            _reset_processing_state()
            st.success(f"Loaded `{SAMPLE_DATASET_PATH.name}` ({len(loaded_df):,} rows).")
        except DatasetLoadError as exc:
            st.error(f"Could not load sample dataset: {exc}")


def _render_overview_section(df: pd.DataFrame, filename: str) -> None:
    st.subheader("2. Dataset Overview")
    overview = get_dataset_overview(df, filename)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Filename", overview["filename"])
    m2.metric("Rows", f"{overview['row_count']:,}")
    m3.metric("Columns", f"{overview['column_count']:,}")
    m4.metric("Total Missing Cells", f"{overview['total_missing']:,}")

    st.markdown("**Column Names:** " + ", ".join(f"`{col}`" for col in overview["columns"]))

    tab_preview, tab_missing, tab_stats = st.tabs(
        ["First 10 Rows", "Missing Values by Column", "Basic Statistics"]
    )
    with tab_preview:
        st.dataframe(df.head(10), use_container_width=True)
    with tab_missing:
        st.dataframe(overview["missing_table"], use_container_width=True, hide_index=True)
    with tab_stats:
        if overview["numeric_stats"].empty:
            st.info("No numeric columns available for descriptive statistics.")
        else:
            st.dataframe(overview["numeric_stats"], use_container_width=True)


def _render_instruction_section(df: pd.DataFrame) -> None:
    st.subheader("3. Natural Language Instructions")

    selected_example = st.selectbox(
        "Optional quick-fill examples",
        options=["(Custom instruction)"] + EXAMPLE_INSTRUCTIONS,
        index=0,
    )
    if selected_example != "(Custom instruction)":
        st.session_state["instruction_text"] = selected_example

    instruction = st.text_area(
        "Describe your data-processing task",
        key="instruction_text",
        height=110,
        placeholder="e.g., Remove duplicate rows, drop missing Customer Name, group Sales by Region, and show top 5.",
    )

    col_exec, col_clear = st.columns([1, 4])
    with col_exec:
        execute_clicked = st.button("Execute", type="primary", use_container_width=True)
    with col_clear:
        if st.button("Clear Results"):
            _reset_processing_state()
            st.rerun()

    if execute_clicked:
        _run_pipeline(df, instruction)

    if st.session_state["last_error"]:
        stage = st.session_state["last_error_stage"] or "Processing"
        st.error(f"**{stage} Error:** {st.session_state['last_error']}")
        if stage == "Groq API":
            if st.button("Retry Groq API Request"):
                _run_pipeline(df, instruction)
                st.rerun()


def _render_plan_and_results(filename: str) -> None:
    ai_plan = st.session_state.get("ai_plan")
    result = st.session_state.get("execution_result")

    if ai_plan is not None:
        st.subheader("4. AI-Generated Operation Plan")
        st.json(ai_plan)

    if result is None:
        return

    st.subheader("5. Results Dashboard")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Original Rows", f"{result.original_rows:,}")
    c2.metric("Processed Rows", f"{result.processed_rows:,}")
    c3.metric("Duplicates Removed", f"{result.duplicates_removed:,}")
    c4.metric("Missing Before", f"{result.missing_before:,}")
    c5.metric("Missing After", f"{result.missing_after:,}")

    st.markdown("**Operations Executed & Processing Summary**")
    summary_rows = [
        {
            "Step": log.step_number,
            "Operation": log.operation.get("type"),
            "Summary": log.description,
            "Rows Before": log.rows_before,
            "Rows After": log.rows_after,
            "Missing Before": log.missing_before,
            "Missing After": log.missing_after,
        }
        for log in result.step_logs
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.markdown("**Processed Dataset Preview**")
    st.dataframe(result.processed_df.head(50), use_container_width=True)
    if len(result.processed_df) > 50:
        st.caption(f"Showing first 50 of {len(result.processed_df):,} processed rows. Download CSV for full output.")

    st.subheader("6. Download Results")
    base_name = filename.rsplit(".", 1)[0]
    csv_bytes = result.processed_df.to_csv(index=False).encode("utf-8")
    instruction = st.session_state.get("instruction_text", "")
    model_name = get_groq_model()
    txt_report = generate_text_report(filename, instruction, result, model_name)
    json_report = generate_json_report(filename, instruction, result, model_name)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            label="Download Processed CSV",
            data=csv_bytes,
            file_name=f"{base_name}_processed.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            label="Download Summary (TXT)",
            data=txt_report.encode("utf-8"),
            file_name=f"{base_name}_summary.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            label="Download Summary (JSON)",
            data=json_report.encode("utf-8"),
            file_name=f"{base_name}_summary.json",
            mime="application/json",
            use_container_width=True,
        )


def _render_accuracy_section(df: pd.DataFrame) -> None:
    st.subheader("7. Accuracy Testing")
    st.write(
        "Evaluates five predefined benchmark tasks on the active dataset by comparing "
        "DataMate AI's safe execution engine against independent Pandas ground truth."
    )

    if st.button("Run Accuracy Tests"):
        st.session_state["accuracy_summary"] = run_accuracy_suite(df)

    summary = st.session_state.get("accuracy_summary")
    if summary is None:
        return

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Total Tasks", summary["total_tasks"])
    a2.metric("Passed", summary["passed_tasks"])
    a3.metric("Failed / N/A", f"{summary['failed_tasks']} / {summary['not_applicable_tasks']}")
    a4.metric("Task Success Rate", f"{summary['task_success_rate']:.1f}%")

    if summary["not_applicable_tasks"] > 0 and summary["applicable_success_rate"] is not None:
        st.info(
            f"Applicable Tasks Success Rate: {summary['applicable_success_rate']:.1f}% "
            f"({summary['passed_tasks']}/{summary['applicable_tasks']} applicable tasks passed)."
        )

    table_data = [
        {
            "Test Case": r.name,
            "Description": r.description,
            "Status": r.status,
            "Expected Rows": r.expected_rows if r.expected_rows is not None else "-",
            "Actual Rows": r.actual_rows if r.actual_rows is not None else "-",
            "Details": r.reason,
        }
        for r in summary["results"]
    ]
    st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)


def main() -> None:
    _init_session_state()
    _render_sidebar()

    st.title("DataMate AI")
    st.markdown(
        "Natural-language data-processing assistant powered by **Groq (`openai/gpt-oss-20b`)** "
        "for structured JSON planning and **Pandas** for safe, deterministic local execution."
    )
    st.divider()

    _render_upload_section()

    df = st.session_state.get("df")
    filename = st.session_state.get("dataset_name")

    if df is not None and filename:
        st.divider()
        _render_overview_section(df, filename)
        st.divider()
        _render_instruction_section(df)
        _render_plan_and_results(filename)
        st.divider()
        _render_accuracy_section(df)
    else:
        st.info("Upload a CSV/Excel file above or click **Load Sample Dataset** to begin.")


if __name__ == "__main__":
    main()
