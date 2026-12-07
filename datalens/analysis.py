"""Run every check on a dataset and collect the results in one object."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .anomaly import AnomalyResult, detect_anomalies
from .issues import Health, Issue, build_issues, health_score
from .profiling import column_summary, dataset_overview, numeric_stats, text_stats
from .quality import OutlierResult, detect_outliers_iqr, duplicate_rows, missing_summary


@dataclass
class Analysis:
    overview: dict
    columns: pd.DataFrame
    numeric: pd.DataFrame
    text: pd.DataFrame
    missing: pd.DataFrame
    duplicates: pd.DataFrame
    outliers: OutlierResult
    anomalies: AnomalyResult | None  # None when anomaly detection was not requested
    issues: list[Issue]
    health: Health


def analyse(
    df: pd.DataFrame,
    iqr_k: float = 1.5,
    contamination: float | None = 0.05,
    anomaly_columns: list[str] | None = None,
) -> Analysis:
    """Profile ``df`` and list its issues. Pass ``contamination=None`` to skip anomaly detection."""
    outliers = detect_outliers_iqr(df, k=iqr_k)
    anomalies = None
    if contamination is not None:
        anomalies = detect_anomalies(df, contamination=contamination, columns=anomaly_columns)
    issues = build_issues(df, outliers, anomalies)
    return Analysis(
        overview=dataset_overview(df),
        columns=column_summary(df),
        numeric=numeric_stats(df),
        text=text_stats(df),
        missing=missing_summary(df),
        duplicates=duplicate_rows(df),
        outliers=outliers,
        anomalies=anomalies,
        issues=issues,
        health=health_score(df, issues),
    )
