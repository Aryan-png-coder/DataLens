"""Data-quality checks: missing values, duplicate rows and IQR outliers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from .profiling import numeric_columns

# Fewer values than this is too little to estimate quartiles sensibly.
MIN_VALUES_FOR_IQR = 4

OUTLIER_SUMMARY_COLUMNS = ["Column", "Q1", "Q3", "IQR", "Lower bound", "Upper bound", "Outliers", "Outlier %", "Note"]


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Missing-value count and share for every column, worst first."""
    rows = len(df)
    missing = df.isna().sum()
    summary = pd.DataFrame(
        {
            "Column": missing.index,
            "Missing": missing.to_numpy(dtype=int),
            "Missing %": (missing.to_numpy() / rows * 100).round(2) if rows else 0.0,
        }
    )
    return summary.sort_values("Missing", ascending=False, kind="stable").reset_index(drop=True)


def duplicate_count(df: pd.DataFrame) -> int:
    """Number of rows that repeat an earlier row (the first copy is not counted)."""
    return int(df.duplicated(keep="first").sum())


def duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Every row that belongs to a duplicate group, with identical rows adjacent."""
    duplicated = df[df.duplicated(keep=False)]
    if duplicated.empty:
        return duplicated
    order = pd.util.hash_pandas_object(duplicated, index=False).sort_values(kind="stable").index
    return duplicated.loc[order]


@dataclass
class OutlierResult:
    summary: pd.DataFrame  # one row per numeric column
    mask: pd.DataFrame  # boolean, same index as the data, one column per numeric column

    @property
    def row_mask(self) -> pd.Series:
        """True for rows with an outlier in at least one column."""
        return self.mask.any(axis=1)

    @property
    def row_count(self) -> int:
        return int(self.row_mask.sum())


def iqr_bounds(series: pd.Series, k: float = 1.5) -> tuple[float, float, float, float, float] | None:
    """Return (q1, q3, iqr, lower, upper), or None when the IQR rule cannot apply."""
    values = series.dropna()
    if len(values) < MIN_VALUES_FOR_IQR:
        return None
    q1 = float(values.quantile(0.25))
    q3 = float(values.quantile(0.75))
    iqr = q3 - q1
    if not math.isfinite(iqr):
        return None
    return q1, q3, iqr, q1 - k * iqr, q3 + k * iqr


def detect_outliers_iqr(df: pd.DataFrame, k: float = 1.5, columns: list[str] | None = None) -> OutlierResult:
    """Flag values outside [Q1 - k*IQR, Q3 + k*IQR] in each numeric column.

    Columns whose IQR is zero (at least half the values are identical) are
    skipped: the rule would otherwise flag every value that differs at all.
    """
    if k <= 0:
        raise ValueError("The IQR multiplier must be greater than 0.")
    available = numeric_columns(df)
    selected = available if columns is None else [column for column in columns if column in available]

    mask = pd.DataFrame(False, index=df.index, columns=selected)
    rows = len(df)
    records = []
    for column in selected:
        series = df[column]
        bounds = iqr_bounds(series, k)
        record = {"Column": column, "Q1": None, "Q3": None, "IQR": None, "Lower bound": None,
                  "Upper bound": None, "Outliers": 0, "Outlier %": 0.0, "Note": ""}
        if bounds is None:
            record["Note"] = "Skipped: not enough values"
        else:
            q1, q3, iqr, lower, upper = bounds
            record.update({"Q1": q1, "Q3": q3, "IQR": iqr})
            if iqr == 0:
                record["Note"] = "Skipped: IQR is 0 (values too concentrated)"
            else:
                flagged = (series < lower) | (series > upper)
                mask[column] = flagged
                count = int(flagged.sum())
                record.update(
                    {
                        "Lower bound": lower,
                        "Upper bound": upper,
                        "Outliers": count,
                        "Outlier %": round(count / rows * 100, 2) if rows else 0.0,
                    }
                )
        records.append(record)

    summary = pd.DataFrame.from_records(records, columns=OUTLIER_SUMMARY_COLUMNS)
    for column in ["Q1", "Q3", "IQR", "Lower bound", "Upper bound"]:
        summary[column] = pd.to_numeric(summary[column], errors="coerce")
    return OutlierResult(summary=summary, mask=mask)
