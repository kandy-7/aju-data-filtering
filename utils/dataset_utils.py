"""Dataset loading and inspection utilities."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd


class DatasetLoadError(Exception):
    """Raised when an uploaded or local dataset cannot be parsed or is empty."""


CSV_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin1")


def load_csv_bytes(raw_bytes: bytes, filename: str = "dataset.csv") -> pd.DataFrame:
    """Parse CSV bytes using fallback encodings and validate non-empty contents."""
    if not raw_bytes:
        raise DatasetLoadError(f"Uploaded file '{filename}' is empty.")

    last_decode_error: Exception | None = None
    for encoding in CSV_ENCODINGS:
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_decode_error = exc
        except pd.errors.EmptyDataError as exc:
            raise DatasetLoadError(f"File '{filename}' contains no rows or columns.") from exc
        except pd.errors.ParserError as exc:
            raise DatasetLoadError(f"Failed to parse CSV '{filename}': {exc}") from exc
        except Exception as exc:
            raise DatasetLoadError(f"Error reading '{filename}': {exc}") from exc
    else:
        raise DatasetLoadError(
            f"Unable to decode '{filename}' with supported encodings ({', '.join(CSV_ENCODINGS)}): {last_decode_error}"
        )

    if df.empty or len(df.columns) == 0:
        raise DatasetLoadError(f"Dataset '{filename}' has 0 data rows or 0 columns.")
    return df


def load_excel_bytes(raw_bytes: bytes, filename: str = "dataset.xlsx") -> pd.DataFrame:
    """Parse Excel bytes (.xlsx/.xls) and validate non-empty contents."""
    if not raw_bytes:
        raise DatasetLoadError(f"Uploaded file '{filename}' is empty.")
    try:
        df = pd.read_excel(io.BytesIO(raw_bytes), engine="openpyxl")
    except Exception as exc:
        raise DatasetLoadError(f"Failed to read Excel file '{filename}': {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise DatasetLoadError(f"Dataset '{filename}' has 0 data rows or 0 columns.")
    return df


def load_uploaded_dataset(uploaded_file: Any) -> tuple[pd.DataFrame, str]:
    """Load a Streamlit UploadedFile or file-like object into a DataFrame."""
    filename = getattr(uploaded_file, "name", "uploaded_dataset.csv")
    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    lower_name = filename.lower()

    if lower_name.endswith(".xlsx"):
        return load_excel_bytes(raw_bytes, filename), filename
    if lower_name.endswith(".csv"):
        return load_csv_bytes(raw_bytes, filename), filename

    raise DatasetLoadError(
        f"Unsupported file format for '{filename}'. Please upload a .csv or .xlsx file."
    )


def load_local_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV or Excel dataset from disk."""
    file_path = Path(path)
    if not file_path.exists():
        raise DatasetLoadError(f"Dataset file not found: {file_path}")
    raw_bytes = file_path.read_bytes()
    if file_path.suffix.lower() == ".xlsx":
        return load_excel_bytes(raw_bytes, file_path.name)
    return load_csv_bytes(raw_bytes, file_path.name)


def get_dataset_overview(df: pd.DataFrame, filename: str) -> dict[str, Any]:
    """Compute overview metadata, missing-value table, and descriptive statistics."""
    missing_series = df.isna().sum()
    missing_df = pd.DataFrame(
        {
            "Column": df.columns.astype(str),
            "Data Type": [str(dtype) for dtype in df.dtypes],
            "Missing Values": [int(missing_series[col]) for col in df.columns],
            "Missing (%)": [round(float(missing_series[col]) / len(df) * 100, 2) if len(df) else 0.0 for col in df.columns],
        }
    )

    numeric_cols = df.select_dtypes(include="number")
    numeric_stats = numeric_cols.describe().T if not numeric_cols.empty else pd.DataFrame()

    return {
        "filename": filename,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": [str(col) for col in df.columns],
        "total_missing": int(missing_series.sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_table": missing_df,
        "numeric_stats": numeric_stats,
    }
