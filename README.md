# DataMate AI – Natural Language Data Assistant

## Project Overview

**DataMate AI** is an AI-powered tabular data assistant built with Python, Streamlit, Pandas, and the Groq API. Business users can upload CSV (or Excel) datasets, inspect dataset quality, describe data-processing tasks in plain English, review an AI-generated structured JSON plan, execute operations safely using Pandas, download processed results, and run automated accuracy benchmarks.

> **Important Architecture Note:** GPT-OSS 20B inference is hosted through the **Groq API**, while **Pandas** performs all actual data processing locally. The application never generates or executes LLM-written Python code (`eval`/`exec` are never used).

## Problem Statement

Non-technical business users frequently need to clean, filter, aggregate, and rank tabular datasets without writing Pandas or SQL code. Simultaneously, executing arbitrary LLM-generated code poses security and reliability risks. DataMate AI solves this by constraining the LLM (`openai/gpt-oss-20b`) to emit a structured JSON plan over an explicit allowlist of 14 validated Pandas operations.

## Architecture

1. **Streamlit UI (`app.py`)**: Handles dataset upload, schema inspection, natural-language input, plan display, metrics dashboard, file downloads, and accuracy testing.
2. **Prompt Builder (`engine/prompt_builder.py`)**: Injects dynamic dataset column names, inferred types, and missing counts into a strict JSON-only prompt.
3. **Groq Client (`engine/groq_client.py`)**: Calls the Groq Python SDK with error handling for missing keys, invalid keys, rate limits, network errors, and malformed JSON.
4. **Plan Validator (`engine/validator.py`)**: Validates every operation against the 14-operation allowlist, checks column existence sequentially across schema-changing operations (`group_by_*`, `select_columns`, `rename_columns`), enforces numeric column checks, and validates bounds.
5. **Safe Pandas Execution Engine (`engine/processor.py`)**: Executes validated operations on a deep copy of the original DataFrame, preserving source data and logging row/missing-value metrics per step.
6. **Utilities (`utils/`)**: Encoding-resilient CSV/Excel loading (`dataset_utils.py`) and TXT/JSON summary report generation (`report_generator.py`).

## Technology Stack

- **Python** (3.11+)
- **Streamlit** – interactive web frontend
- **Pandas** – local data processing engine
- **Groq Python SDK** – hosted LLM inference
- **GPT-OSS 20B (`openai/gpt-oss-20b`)** – natural language to JSON planning model
- **python-dotenv** – environment variable management
- **OpenPyXL** – Excel (`.xlsx`) support
- **Pytest** – automated unit and accuracy testing

## Model & API Reference

- **Model Name:** `openai/gpt-oss-20b`
- **Model Source:** [https://huggingface.co/openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b)
- **Model License:** Apache 2.0 (see model card on Hugging Face for full license terms)
- **Groq API Documentation:** [https://console.groq.com/docs](https://console.groq.com/docs)

## Groq API Setup

1. Create a Groq API key from the [Groq Console](https://console.groq.com/).
2. Copy `.env.example` to `.env` inside `datamate-ai/`:
   ```powershell
   Copy-Item .env.example .env
   ```
3. Edit `.env` and set your key:
   ```env
   GROQ_API_KEY=your_api_key_here
   GROQ_MODEL=openai/gpt-oss-20b
   ```

## Installation & Execution (PowerShell)

```powershell
cd "datamate-ai"
pip install -r requirements.txt
pytest -v
streamlit run app.py
```

## Supported Operations (Allowlisted)

1. `remove_duplicates` – Remove duplicate rows (all columns or specified `subset`).
2. `drop_missing` – Drop rows with missing values (all columns or a specified `column`).
3. `fill_missing_mean` – Fill missing numeric values with the column mean.
4. `fill_missing_median` – Fill missing numeric values with the column median.
5. `fill_missing_mode` – Fill missing values with the column mode.
6. `filter_greater_than` – Keep rows where a numeric column `>` `value`.
7. `filter_less_than` – Keep rows where a numeric column `<` `value`.
8. `filter_equals` – Keep rows where a column `==` `value`.
9. `sort` – Sort rows by a column (`ascending: true/false`).
10. `group_by_sum` – Group by a column and sum a numeric column.
11. `group_by_mean` – Group by a column and average a numeric column.
12. `top_n` – Sort descending by a numeric column and return top `n` rows (`1 <= n <= 10000`).
13. `select_columns` – Keep only specified columns.
14. `rename_columns` – Rename columns using a `{old: new}` mapping.

## Accuracy Testing Methodology

`tests/test_accuracy.py` (also runnable directly from the **Accuracy Testing** section of the Streamlit UI) evaluates five predefined tasks on the active dataset:

1. **Duplicate removal**
2. **Missing-value handling** (`drop_missing` on `Customer Name`)
3. **Grouped sales aggregation** (`group_by_sum` of `Sales` by `Region`)
4. **Top five products** (`group_by_sum` of `Sales` by `Product Name` + `top_n` 5)
5. **Numerical filtering** (`filter_greater_than` where `Sales > 5000`)

Each test independently computes the expected DataFrame using pure Pandas, runs DataMate AI's execution engine, compares actual vs. expected DataFrames, reports `PASS` / `FAIL` (or `NOT APPLICABLE` if required columns are absent), and computes:

$$\text{Task Success Rate} = \frac{\text{Number of Passed Tasks}}{\text{Total Tasks}} \times 100$$

## Known Limitations

- **Single-pipeline execution:** Each request executes one sequential pipeline; multi-branch outputs (e.g., returning two separate summary tables in one run) require separate executions.
- **Exact operation allowlist:** Operations outside the 14 supported transforms (e.g., pivot tables, regex extraction, date-part grouping, multi-column joins, or row-count-only scalar outputs) are rejected safely rather than approximated.
- **Case-sensitive column matching & exact equality:** `filter_equals` uses exact value matching and column names must match the uploaded dataset's casing.
- **External API dependency:** Natural-language parsing requires an active internet connection and valid Groq API quota; if unavailable, the UI reports the error and allows retrying.
