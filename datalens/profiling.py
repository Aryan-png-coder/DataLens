"""Data profiling: dimensions, data types and summary statistics."""

from __future__ import annotations

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_float_dtype,
    is_integer_dtype,
)

from .loader import is_text_column

# A text column is reported as "mostly numeric" when at least this share of
# its values can be read as numbers.
NUMERIC_TEXT_THRESHOLD = 0.8


def numeric_columns(df: pd.DataFrame) -> list[str]:
    """Numeric columns (integers and decimals; booleans are not included)."""
    return df.select_dtypes(include="number").columns.tolist()


def text_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if is_text_column(df[column])]


def friendly_dtype(series: pd.Series) -> str:
    if is_bool_dtype(series):
        return "Boolean"
    if is_integer_dtype(series):
        return "Integer"
    if is_float_dtype(series):
        return "Decimal"
    if is_datetime64_any_dtype(series):
        return "Date/Time"
    if is_text_column(series):
        return "Text"
    return str(series.dtype)


def dataset_overview(df: pd.DataFrame) -> dict:
    """Headline numbers for the whole dataset."""
    rows, columns = df.shape
    cells = rows * columns
    missing = int(df.isna().sum().sum())
    numeric = numeric_columns(df)
    text = text_columns(df)
    return {
        "rows": rows,
        "columns": columns,
        "numeric_columns": len(numeric),
        "text_columns": len(text),
        "other_columns": columns - len(numeric) - len(text),
        "missing_cells": missing,
        "missing_pct": (missing / cells * 100) if cells else 0.0,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
    }


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: type, completeness, uniqueness and an example."""
    rows = len(df)
    records = []
    for column in df.columns:
        series = df[column]
        present = series.dropna()
        missing = rows - len(present)
        records.append(
            {
                "Column": column,
                "Type": friendly_dtype(series),
                "Non-null": len(present),
                "Missing": missing,
                "Missing %": round(missing / rows * 100, 2) if rows else 0.0,
                "Unique": int(present.nunique()),
                "Example": str(present.iloc[0]) if len(present) else "",
            }
        )
    return pd.DataFrame.from_records(
        records, columns=["Column", "Type", "Non-null", "Missing", "Missing %", "Unique", "Example"]
    )


def numeric_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Basic statistics for every numeric column."""
    columns = ["Column", "Count", "Mean", "Std", "Min", "25%", "Median", "75%", "Max"]
    numeric = numeric_columns(df)
    if not numeric:
        return pd.DataFrame(columns=columns)
    stats = df[numeric].describe().T
    stats = stats.rename(
        columns={"count": "Count", "mean": "Mean", "std": "Std", "min": "Min", "50%": "Median", "max": "Max"}
    )
    stats["Count"] = stats["Count"].astype(int)
    stats.insert(0, "Column", stats.index)
    return stats.reset_index(drop=True)[columns]


def text_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Most common value and cardinality for every text column."""
    columns = ["Column", "Count", "Unique", "Most common", "Frequency"]
    records = []
    for column in text_columns(df):
        present = df[column].dropna()
        counts = present.astype(str).value_counts()
        records.append(
            {
                "Column": column,
                "Count": len(present),
                "Unique": int(counts.size),
                "Most common": counts.index[0] if counts.size else "",
                "Frequency": int(counts.iloc[0]) if counts.size else 0,
            }
        )
    return pd.DataFrame.from_records(records, columns=columns)


def text_to_numeric(series: pd.Series) -> pd.Series:
    """Parse a text column as numbers; unreadable values become NaN."""
    stripped = series.astype(object).map(lambda value: value.strip() if isinstance(value, str) else value)
    return pd.to_numeric(stripped, errors="coerce")


def detect_type_issues(df: pd.DataFrame, threshold: float = NUMERIC_TEXT_THRESHOLD) -> pd.DataFrame:
    """Find text columns whose values are (almost) all numbers.

    These are usually numeric columns polluted by a few stray entries such as
    "abc" or "12 kg", which forces the whole column to be stored as text.
    """
    columns = ["Column", "Numeric values", "Non-numeric values", "Examples of non-numeric values"]
    records = []
    for column in text_columns(df):
        present = df[column].dropna()
        if present.empty:
            continue
        parsed = text_to_numeric(present)
        numeric_count = int(parsed.notna().sum())
        if numeric_count / len(present) < threshold:
            continue
        bad_values = present[parsed.isna()].astype(str).unique()[:3]
        records.append(
            {
                "Column": column,
                "Numeric values": numeric_count,
                "Non-numeric values": len(present) - numeric_count,
                "Examples of non-numeric values": ", ".join(bad_values),
            }
        )
    return pd.DataFrame.from_records(records, columns=columns)
