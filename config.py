"""Application configuration for DataMate AI."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
SAMPLE_DATASET_PATH = BASE_DIR / "data" / "sample_dataset.csv"

load_dotenv(dotenv_path=ENV_PATH, override=False)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
MAX_TOP_N = 10000
LLM_TIMEOUT_SECONDS = 30.0
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 1024

ALLOWED_OPERATIONS: tuple[str, ...] = (
    "remove_duplicates",
    "drop_missing",
    "fill_missing_mean",
    "fill_missing_median",
    "fill_missing_mode",
    "filter_greater_than",
    "filter_less_than",
    "filter_equals",
    "sort",
    "group_by_sum",
    "group_by_mean",
    "top_n",
    "select_columns",
    "rename_columns",
)


def get_groq_api_key() -> str:
    """Return the configured Groq API key from the environment."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    return os.getenv("GROQ_API_KEY", "").strip()


def get_groq_model() -> str:
    """Return the configured Groq model identifier."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip()
    return model or DEFAULT_GROQ_MODEL


GROQ_API_KEY = get_groq_api_key()
GROQ_MODEL = get_groq_model()
