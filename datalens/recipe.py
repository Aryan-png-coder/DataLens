"""Cleaning recipe: an ordered list of steps, applied to the data or exported as a Python script."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from .checks import is_valid_email, is_valid_phone, parse_dates
from .loader import EXTRA_NA_VALUES

# Steps always run in this order, whatever order they were chosen in.
ACTION_ORDER = [
    "trim",
    "merge_categories",
    "to_number",
    "to_date",
    "invalid_to_missing",
    "drop_column",
    "drop_duplicates",
    "remove_anomalies",
    "cap_outliers",
    "remove_outliers",
    "drop_missing_rows",
    "fill_missing",
]
FILL_LABELS = {"median": "median", "mean": "mean", "zero": "0", "mode": "most common value", "unknown": "'Unknown'"}
CONVERSIONS = {"to_number", "to_date"}


@dataclass
class Step:
    action: str
    column: str | None = None
    params: dict = field(default_factory=dict)


@dataclass
class CleanResult:
    df: pd.DataFrame  # cleaned data with a fresh 0..n-1 index
    log: list[str]  # one line per step
    removed_rows: pd.DataFrame  # original rows that were removed
    removed_columns: list[str]
    changed_cells: pd.DataFrame  # columns: Column, Cells changed


def normalise(steps: list[Step]) -> list[Step]:
    """Drop repeated steps and sort into the fixed running order."""
    unique: dict[tuple, Step] = {}
    for step in steps:
        if step.action not in ACTION_ORDER:
            raise ValueError(f"Unknown cleaning action: {step.action}")
        unique.setdefault((step.action, step.column), step)
    return sorted(unique.values(), key=lambda step: ACTION_ORDER.index(step.action))


def _count(number: int, word: str, plural: str | None = None) -> str:
    return f"{number:,} {word if number == 1 else (plural or word + 's')}"


def _fill_value(series: pd.Series, strategy: str):
    if strategy == "zero":
        return 0
    if strategy == "unknown":
        return "Unknown"
    if not series.notna().any():
        return None
    if strategy == "mode":
        return series.mode(dropna=True).iloc[0]
    if not is_numeric_dtype(series):
        return None
    return series.median() if strategy == "median" else series.mean()


def _apply_step(df: pd.DataFrame, step: Step, anomaly_mask: pd.Series | None) -> tuple[pd.DataFrame, str]:
    action, column, params = step.action, step.column, step.params
    if column is not None and column not in df.columns:
        return df, f"Skipped a step for '{column}': the column was removed earlier."

    if action == "trim":
        before = df[column]
        df[column] = before.map(lambda v: (v.strip() or np.nan) if isinstance(v, str) else v)
        changed = int(before.map(lambda v: isinstance(v, str) and v != v.strip()).sum())
        return df, f"Trimmed extra spaces from {_count(changed, 'value')} in '{column}'."

    if action == "merge_categories":
        mapping = params["mapping"]
        changed = int(df[column].map(lambda v: isinstance(v, str) and v.strip() in mapping).sum())
        df[column] = df[column].map(lambda v: mapping.get(v.strip(), v) if isinstance(v, str) else v)
        return df, f"Merged {_count(changed, 'value')} in '{column}' into the most common spelling."

    if action == "to_number":
        present = int(df[column].notna().sum())
        df[column] = pd.to_numeric(df[column].map(lambda v: v.strip() if isinstance(v, str) else v), errors="coerce")
        lost = present - int(df[column].notna().sum())
        note = f" ({_count(lost, 'non-numeric entry', 'non-numeric entries')} became missing)" if lost else ""
        return df, f"Converted '{column}' from text to numbers{note}."

    if action == "to_date":
        present = int(df[column].notna().sum())
        df[column] = parse_dates(df[column], dayfirst=params.get("dayfirst", False))
        lost = present - int(df[column].notna().sum())
        note = f" ({_count(lost, 'unreadable value')} became missing)" if lost else ""
        return df, f"Converted '{column}' from text to dates{note}."

    if action == "invalid_to_missing":
        check = is_valid_email if params["kind"] == "email" else is_valid_phone
        invalid = df[column].notna() & ~df[column].map(check).astype(bool)
        df[column] = df[column].where(~invalid)
        label = "email address" if params["kind"] == "email" else "phone number"
        return df, f"Cleared {_count(int(invalid.sum()), f'invalid {label}', f'invalid {label}es' if label.endswith('s') else None)} in '{column}'."

    if action == "drop_column":
        return df.drop(columns=[column]), f"Dropped the column '{column}'."

    if action == "drop_duplicates":
        before = len(df)
        df = df.drop_duplicates()
        return df, f"Removed {_count(before - len(df), 'duplicate record')}."

    if action == "remove_anomalies":
        if anomaly_mask is None:
            raise ValueError("anomaly_mask is required for the remove_anomalies step")
        flagged = anomaly_mask.reindex(df.index, fill_value=False).astype(bool)
        return df[~flagged], f"Removed {_count(int(flagged.sum()), 'record')} flagged as anomalies."

    if action in ("cap_outliers", "remove_outliers"):
        if not is_numeric_dtype(df[column]):
            return df, f"Skipped the outlier step for '{column}': the column is not numeric."
        lower, upper = params["lower"], params["upper"]
        outside = (df[column] < lower) | (df[column] > upper)
        count = int(outside.sum())
        if action == "cap_outliers":
            df[column] = df[column].clip(lower, upper)
            return df, f"Capped {_count(count, 'outlier')} in '{column}' to the range {lower:,.6g} to {upper:,.6g}."
        return df[~outside], f"Removed {_count(count, 'record')} with outliers in '{column}'."

    if action == "drop_missing_rows":
        before = len(df)
        df = df[df[column].notna()]
        return df, f"Removed {_count(before - len(df), 'record')} with no value in '{column}'."

    if action == "fill_missing":
        strategy = params["strategy"]
        missing = int(df[column].isna().sum())
        value = _fill_value(df[column], strategy)
        if value is None:
            return df, f"Skipped filling '{column}': it has no suitable values to fill from."
        df[column] = df[column].where(df[column].notna(), value)
        return df, f"Filled {_count(missing, 'missing value')} in '{column}' with the {FILL_LABELS[strategy]}."

    raise ValueError(f"Unknown cleaning action: {action}")


def _changed_cells(original: pd.DataFrame, cleaned: pd.DataFrame, converted: set[str]) -> pd.DataFrame:
    records = []
    for column in cleaned.columns:
        before, after = original.loc[cleaned.index, column], cleaned[column]
        if column in converted:
            changed = before.notna() & after.isna()  # the type changed; count only values that were lost
        else:
            changed = (before.astype(object) != after.astype(object)) & ~(before.isna() & after.isna())
        count = int(changed.sum())
        if count:
            records.append({"Column": column, "Cells changed": count})
    return pd.DataFrame.from_records(records, columns=["Column", "Cells changed"])


def apply_recipe(df: pd.DataFrame, steps: list[Step], anomaly_mask: pd.Series | None = None) -> CleanResult:
    """Apply the steps to a copy of ``df``. The input is never modified."""
    original = df
    working = df.copy()
    log = []
    ordered = normalise(steps)
    for step in ordered:
        working, message = _apply_step(working, step, anomaly_mask)
        log.append(message)

    converted = {step.column for step in ordered if step.action in CONVERSIONS}
    return CleanResult(
        df=working.reset_index(drop=True),
        log=log,
        removed_rows=original.loc[original.index.difference(working.index)],
        removed_columns=[column for column in original.columns if column not in working.columns],
        changed_cells=_changed_cells(original, working, converted),
    )


# ---------------------------------------------------------------- script export

def _step_code(step: Step) -> list[str]:
    action, params = step.action, step.params
    col = repr(step.column)
    if action == "trim":
        return [f"df[{col}] = df[{col}].map(lambda v: (v.strip() or np.nan) if isinstance(v, str) else v)"]
    if action == "merge_categories":
        return [
            f"mapping = {params['mapping']!r}",
            f"df[{col}] = df[{col}].map(lambda v: mapping.get(v.strip(), v) if isinstance(v, str) else v)",
        ]
    if action == "to_number":
        return [
            f"df[{col}] = pd.to_numeric(",
            f"    df[{col}].map(lambda v: v.strip() if isinstance(v, str) else v), errors=\"coerce\"",
            ")",
        ]
    if action == "to_date":
        return [f"df[{col}] = pd.to_datetime(df[{col}], errors=\"coerce\", dayfirst={params.get('dayfirst', False)!r})"]
    if action == "invalid_to_missing":
        check = "is_valid_email" if params["kind"] == "email" else "is_valid_phone"
        return [
            f"invalid = df[{col}].notna() & ~df[{col}].map({check}).astype(bool)",
            f"df[{col}] = df[{col}].where(~invalid)",
        ]
    if action == "drop_column":
        return [f"df = df.drop(columns=[{col}])"]
    if action == "drop_duplicates":
        return ["df = df.drop_duplicates()"]
    if action == "remove_anomalies":
        return ["df = df[~anomaly.reindex(df.index, fill_value=False)]"]
    if action == "cap_outliers":
        return [f"df[{col}] = df[{col}].clip({params['lower']!r}, {params['upper']!r})"]
    if action == "remove_outliers":
        return [f"df = df[~((df[{col}] < {params['lower']!r}) | (df[{col}] > {params['upper']!r}))]"]
    if action == "drop_missing_rows":
        return [f"df = df[df[{col}].notna()]"]
    if action == "fill_missing":
        strategy = params["strategy"]
        if strategy in ("zero", "unknown"):
            value = "0" if strategy == "zero" else '"Unknown"'
            return [f"df[{col}] = df[{col}].where(df[{col}].notna(), {value})"]
        if strategy == "mode":
            return [
                f"if df[{col}].notna().any():",
                f"    df[{col}] = df[{col}].where(df[{col}].notna(), df[{col}].mode(dropna=True).iloc[0])",
            ]
        return [
            f"if pd.api.types.is_numeric_dtype(df[{col}]) and df[{col}].notna().any():",
            f"    df[{col}] = df[{col}].where(df[{col}].notna(), df[{col}].{strategy}())",
        ]
    raise ValueError(f"Unknown cleaning action: {action}")


STEP_COMMENTS = {
    "trim": "Trim extra spaces in {column}",
    "merge_categories": "Merge spelling variants in {column}",
    "to_number": "Convert {column} from text to numbers",
    "to_date": "Convert {column} from text to dates",
    "invalid_to_missing": "Clear invalid entries in {column}",
    "drop_column": "Drop {column}",
    "drop_duplicates": "Remove duplicate records",
    "remove_anomalies": "Remove records flagged by Isolation Forest",
    "cap_outliers": "Cap outliers in {column}",
    "remove_outliers": "Remove records with outliers in {column}",
    "drop_missing_rows": "Remove records with no value in {column}",
    "fill_missing": "Fill missing values in {column}",
}


def build_script(
    steps: list[Step],
    source_name: str,
    delimiter: str = ",",
    encoding: str = "utf-8",
    contamination: float = 0.05,
    anomaly_columns: list[str] | None = None,
) -> str:
    """Python source that reproduces the recipe on the original CSV file."""
    ordered = normalise(steps)
    actions = {step.action for step in ordered}
    kinds = {step.params.get("kind") for step in ordered if step.action == "invalid_to_missing"}
    stem = source_name.rsplit(".", 1)[0]

    lines = [f'"""Cleaning script generated by DataLens for {source_name}."""', ""]
    if kinds:
        lines.append("import re")
        lines.append("")
    lines += ["import numpy as np", "import pandas as pd"]
    if "remove_anomalies" in actions:
        lines.append("from sklearn.ensemble import IsolationForest")
    lines += [
        "",
        f"INPUT = {source_name!r}",
        f"OUTPUT = {stem + '_cleaned.csv'!r}",
        f"NA_VALUES = {EXTRA_NA_VALUES!r}",
        "",
    ]
    for kind, function in (("email", is_valid_email), ("phone", is_valid_phone)):
        if kind in kinds:
            lines += ["", *inspect.getsource(function).rstrip().splitlines(), ""]
    lines += [
        "",
        "# Load the file the same way DataLens does.",
        f"df = pd.read_csv(INPUT, sep={delimiter!r}, encoding={encoding!r}, na_values=NA_VALUES)",
        "df.columns = [str(name).strip() for name in df.columns]",
        "for column in df.columns:",
        "    if not pd.api.types.is_numeric_dtype(df[column]):",
        "        df[column] = df[column].map(lambda v: np.nan if isinstance(v, str) and not v.strip() else v)",
        'decimals = df.select_dtypes(include="float").columns',
        "df[decimals] = df[decimals].replace([np.inf, -np.inf], np.nan)",
    ]
    if "remove_anomalies" in actions:
        lines += [
            "",
            "# Score every record with Isolation Forest before anything is changed.",
            f"features = df[{list(anomaly_columns or [])!r}].astype(float)",
            "features = features.fillna(features.median())",
            f"model = IsolationForest(n_estimators=200, contamination={contamination!r}, random_state=42)",
            "anomaly = pd.Series(model.fit_predict(features.to_numpy(dtype=float)) == -1, index=df.index)",
        ]
    for step in ordered:
        comment = STEP_COMMENTS[step.action].format(column=f"'{step.column}'")
        lines += ["", f"# {comment}.", *_step_code(step)]
    lines += [
        "",
        "df = df.reset_index(drop=True)",
        "df.to_csv(OUTPUT, index=False)",
        'print(f"Saved {len(df):,} records to {OUTPUT}")',
        "",
    ]
    return "\n".join(lines)
