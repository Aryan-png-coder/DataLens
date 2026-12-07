"""Anomaly detection with Isolation Forest (unsupervised machine learning)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype
from sklearn.ensemble import IsolationForest

from .profiling import numeric_columns

MIN_ROWS = 20
MAX_EXPLAIN_COLUMNS = 12  # beyond this, explanations use distance from typical values


@dataclass
class AnomalyResult:
    mask: pd.Series  # True where the row is flagged as an anomaly
    scores: pd.Series  # higher = more unusual
    columns: list[str]  # columns the model actually used
    message: str | None = None  # set when detection could not run

    @property
    def ok(self) -> bool:
        return self.message is None

    @property
    def count(self) -> int:
        return int(self.mask.sum())


def looks_like_identifier(series: pd.Series) -> bool:
    """True for whole-number columns where nearly every value is different (IDs, row numbers)."""
    present = series.dropna()
    if present.empty or not is_integer_dtype(series):
        return False
    return present.nunique() / len(present) >= 0.95


def default_anomaly_columns(df: pd.DataFrame) -> list[str]:
    """Numeric columns worth feeding to the model: identifiers carry no pattern."""
    return [column for column in numeric_columns(df) if not looks_like_identifier(df[column])]


def _not_run(df: pd.DataFrame, message: str) -> AnomalyResult:
    return AnomalyResult(
        mask=pd.Series(False, index=df.index, name="anomaly"),
        scores=pd.Series(np.nan, index=df.index, name="anomaly_score"),
        columns=[],
        message=message,
    )


def detect_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.05,
    columns: list[str] | None = None,
    random_state: int = 42,
) -> AnomalyResult:
    """Flag records whose combination of numeric values is unusual.

    ``contamination`` is the share of rows expected to be anomalous. Missing
    values are filled with the column median for scoring only; the data itself
    is not modified.
    """
    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be greater than 0 and at most 0.5.")

    available = numeric_columns(df)
    selected = available if columns is None else [column for column in columns if column in available]
    if not selected:
        return _not_run(df, "Anomaly detection needs at least one numeric column.")
    if len(df) < MIN_ROWS:
        return _not_run(df, f"Anomaly detection needs at least {MIN_ROWS} rows (this dataset has {len(df)}).")

    features = _features(df, selected)
    usable = list(features.columns)
    if not usable:
        return _not_run(df, "The selected numeric columns have no variation to analyse.")

    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=random_state)
    matrix = features.to_numpy(dtype=float)
    predictions = model.fit_predict(matrix)
    scores = -model.score_samples(matrix)

    return AnomalyResult(
        mask=pd.Series(predictions == -1, index=df.index, name="anomaly"),
        scores=pd.Series(scores, index=df.index, name="anomaly_score"),
        columns=usable,
    )

def _features(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Model input: varying numeric columns with missing values filled by the median."""
    features = df[columns].astype(float).replace([np.inf, -np.inf], np.nan)
    features = features[[column for column in columns if features[column].nunique(dropna=True) > 1]]
    return features.fillna(features.median())


def explain_anomalies(df: pd.DataFrame, result: AnomalyResult, top: int = 2, random_state: int = 42) -> pd.Series:
    """For each flagged record, name the columns that contribute most to its score.

    A column's contribution is how much the record's anomaly score falls when the
    model is refitted without that column. Returns text such as
    "years_experience 34 (typical 12), age 22 (typical 41)".
    """
    flagged = result.mask[result.mask].index
    if not result.ok or len(flagged) == 0:
        return pd.Series(dtype=object, name="Main drivers")

    features = _features(df, result.columns)
    typical = features.median()
    if len(result.columns) == 1 or len(result.columns) > MAX_EXPLAIN_COLUMNS:
        spread = (features.quantile(0.75) - features.quantile(0.25)).replace(0, np.nan)
        contribution = ((features.loc[flagged] - typical).abs() / spread).fillna(0)
    else:
        contribution = pd.DataFrame(index=flagged, columns=result.columns, dtype=float)
        for column in result.columns:
            others = features.drop(columns=column)
            model = IsolationForest(n_estimators=100, random_state=random_state).fit(others.to_numpy(dtype=float))
            without = -model.score_samples(others.loc[flagged].to_numpy(dtype=float))
            contribution[column] = result.scores.loc[flagged].to_numpy() - without

    def describe(row_label) -> str:
        ranked = contribution.loc[row_label].sort_values(ascending=False)
        chosen = [column for column in ranked.index[:top] if ranked[column] > 0] or [ranked.index[0]]
        return ", ".join(
            f"{column} {df.at[row_label, column]:,.6g} (typical {typical[column]:,.6g})"
            if pd.notna(df.at[row_label, column]) else f"{column} missing"
            for column in chosen
        )

    return pd.Series([describe(label) for label in flagged], index=flagged, name="Main drivers", dtype=object)
