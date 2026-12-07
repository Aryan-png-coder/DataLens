"""Turn the raw checks into a ranked list of issues, each with fix options, and a health score."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd
from pandas.api.types import is_integer_dtype

from .anomaly import AnomalyResult
from .checks import category_variants, constant_columns, date_columns, format_columns, whitespace_columns
from .profiling import detect_type_issues, numeric_columns, text_to_numeric
from .quality import OutlierResult
from .recipe import Step

NO_FIX = "none"
SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}
SCORED_DIMENSIONS = ("completeness", "uniqueness", "consistency", "validity")
DIMENSION_HELP = {
    "completeness": "Records with no missing values.",
    "uniqueness": "Records that do not repeat an earlier record.",
    "consistency": "Records free of type, spelling and spacing problems.",
    "validity": "Records with no outliers or invalid formats.",
}
GRADES = [(95, "A", "Excellent"), (85, "B", "Good"), (70, "C", "Fair"), (50, "D", "Poor"), (0, "E", "Critical")]
SPARSE_SHARE = 0.4  # from this share of missing values, dropping the column is the suggested fix


@dataclass
class Fix:
    key: str
    label: str
    steps: list[Step]
    recommended: bool = False


@dataclass
class Issue:
    id: str
    kind: str
    dimension: str  # one of SCORED_DIMENSIONS, or "structure" / "review" (not scored)
    severity: str  # high | medium | low
    column: str | None
    title: str
    detail: str
    count: int  # records affected
    mask: pd.Series  # True for affected records
    fixes: list[Fix] = field(default_factory=list)

    @property
    def recommended(self) -> str:
        return next((fix.key for fix in self.fixes if fix.recommended), NO_FIX)

    def steps_for(self, fix_key: str) -> list[Step]:
        return next((fix.steps for fix in self.fixes if fix.key == fix_key), [])


@dataclass
class Health:
    score: int  # 0-100: share of records with no scored issue
    grade: str
    label: str
    dimensions: dict[str, float]  # share of records passing each dimension, 0-100
    affected: dict[str, int]  # records failing each dimension
    clean_rows: int
    rows: int


def _severity(share: float, floor: str = "low") -> str:
    level = "high" if share >= 0.2 else "medium" if share >= 0.02 else "low"
    return level if SEVERITY_RANK[level] <= SEVERITY_RANK[floor] else floor


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    return f"{count:,} {singular if count == 1 else (plural or singular + 's')}"


def _missing_issue(df: pd.DataFrame, column: str, kind: str) -> Issue | None:
    mask = df[column].isna()
    count, rows = int(mask.sum()), len(df)
    if not count:
        return None
    share = count / rows
    drop_column = Fix("drop_column", "Drop the column", [Step("drop_column", column)], recommended=share >= SPARSE_SHARE)
    drop_rows = Fix("drop_rows", "Remove these records", [Step("drop_missing_rows", column)])

    if count == rows:
        return Issue(
            f"missing:{column}", "missing", "completeness", "high", column, f"'{column}' is completely empty",
            "The column has no values at all.", count, mask, [Fix("drop_column", "Drop the column",
                                                                 [Step("drop_column", column)], recommended=True)],
        )

    def fill(key: str, label: str, strategy: str, recommended: bool = False, convert: bool = False) -> Fix:
        steps = ([Step("to_number", column)] if convert else []) + [Step("fill_missing", column, {"strategy": strategy})]
        return Fix(key, label, steps, recommended)

    few = share < SPARSE_SHARE
    if kind == "numeric":
        fixes = [fill("fill_median", "Fill with the median", "median", few), fill("fill_mean", "Fill with the mean", "mean")]
    elif kind == "numeric_text":
        fixes = [fill("convert_fill", "Convert to numbers and fill with the median", "median", few, convert=True)]
    elif kind == "date_text":
        fixes = []
    else:
        fixes = [fill("fill_mode", "Fill with the most common value", "mode", few),
                 fill("fill_unknown", "Fill with 'Unknown'", "unknown")]
    fixes.append(drop_rows)
    if not few:
        fixes.append(drop_column)
    return Issue(
        f"missing:{column}", "missing", "completeness", _severity(share), column,
        f"'{column}' has {_plural(count, 'missing value')}", f"{share:.1%} of records have no value in this column.",
        count, mask, fixes,
    )


def build_issues(df: pd.DataFrame, outliers: OutlierResult, anomalies: AnomalyResult | None = None) -> list[Issue]:
    """Every detected problem, most severe first."""
    rows = len(df)
    if rows == 0:
        return []
    issues: list[Issue] = []
    numeric = set(numeric_columns(df))
    type_issues = detect_type_issues(df)
    numeric_text = set(type_issues["Column"])
    dates = date_columns(df, skip=numeric_text)

    duplicated = df.duplicated()
    if duplicated.any():
        count = int(duplicated.sum())
        issues.append(Issue(
            "duplicates", "duplicates", "uniqueness", _severity(count / rows, floor="medium"), None,
            f"{_plural(count, 'duplicate record')}", "These records repeat an earlier record exactly.", count,
            duplicated, [Fix("remove", "Remove duplicates", [Step("drop_duplicates")], recommended=True)],
        ))

    for column in df.columns:
        kind = ("numeric" if column in numeric else "numeric_text" if column in numeric_text
                else "date_text" if column in dates else "text")
        issue = _missing_issue(df, column, kind)
        if issue:
            issues.append(issue)

    for _, row in type_issues.iterrows():
        column, bad = row["Column"], int(row["Non-numeric values"])
        present = df[column].dropna()
        mask = pd.Series(False, index=df.index)
        mask.loc[present.index[text_to_numeric(present).isna()]] = True
        detail = (
            f"{_plural(bad, 'entry is not a number', 'entries are not numbers')} "
            f"(for example: {row['Examples of non-numeric values']}). Converting turns them into missing values."
            if bad else "Every value is a number, but the column is stored as text."
        )
        issues.append(Issue(
            f"type:{column}", "type", "consistency", _severity(bad / rows, floor="medium"), column,
            f"'{column}' holds numbers stored as text", detail, bad, mask,
            [Fix("convert", "Convert to numbers", [Step("to_number", column)], recommended=True),
             Fix("convert_fill", "Convert and fill gaps with the median",
                 [Step("to_number", column), Step("fill_missing", column, {"strategy": "median"})])],
        ))

    for column, (dayfirst, unreadable) in dates.items():
        bad = int(unreadable.sum())
        detail = (f"{_plural(bad, 'value is not a readable date', 'values are not readable dates')}. "
                  "Converting turns them into missing values." if bad
                  else "Every value is a date, but the column is stored as text.")
        issues.append(Issue(
            f"date:{column}", "date", "consistency", _severity(bad / rows), column,
            f"'{column}' holds dates stored as text", detail, bad, unreadable,
            [Fix("convert", "Convert to dates", [Step("to_date", column, {"dayfirst": dayfirst})], recommended=True)],
        ))

    for column, mask in whitespace_columns(df).items():
        count = int(mask.sum())
        issues.append(Issue(
            f"spaces:{column}", "spaces", "consistency", _severity(count / rows), column,
            f"'{column}' has {_plural(count, 'value')} with extra spaces",
            "Leading or trailing spaces make identical values look different.", count, mask,
            [Fix("trim", "Trim the spaces", [Step("trim", column)], recommended=True)],
        ))

    for column, (mapping, mask) in category_variants(df, skip=numeric_text | set(dates)).items():
        count = int(mask.sum())
        examples = "; ".join(f"'{variant}' → '{canonical}'" for variant, canonical in list(mapping.items())[:3])
        issues.append(Issue(
            f"category:{column}", "category", "consistency", _severity(count / rows), column,
            f"'{column}' has inconsistent spellings",
            f"{_plural(count, 'value differs', 'values differ')} only by letter case or spacing ({examples}).", count,
            mask, [Fix("merge", "Use the most common spelling", [Step("merge_categories", column, {"mapping": mapping})],
                       recommended=True)],
        ))

    for column, (kind, mask) in format_columns(df).items():
        count = int(mask.sum())
        label = "email address" if kind == "email" else "phone number"
        issues.append(Issue(
            f"{kind}:{column}", kind, "validity", _severity(count / rows), column,
            f"'{column}' has {_plural(count, f'invalid {label}', f'invalid {label}es' if kind == 'email' else None)}",
            "These entries do not have a valid format. Check them before clearing.", count, mask,
            [Fix("clear", "Clear the invalid entries", [Step("invalid_to_missing", column, {"kind": kind})])],
        ))

    for _, row in outliers.summary.iterrows():
        count = int(row["Outliers"])
        if not count:
            continue
        column, lower, upper = row["Column"], float(row["Lower bound"]), float(row["Upper bound"])
        if is_integer_dtype(df[column]):
            lower, upper = math.ceil(lower), math.floor(upper)
        bounds = {"lower": lower, "upper": upper}
        issues.append(Issue(
            f"outliers:{column}", "outliers", "validity", _severity(count / rows), column,
            f"'{column}' has {_plural(count, 'outlier')}",
            f"Values outside the expected range {lower:,.6g} to {upper:,.6g} (IQR method). "
            "Unusual values are not always wrong.", count, outliers.mask[column],
            [Fix("cap", "Cap to the expected range", [Step("cap_outliers", column, bounds)]),
             Fix("remove", "Remove these records", [Step("remove_outliers", column, bounds)])],
        ))

    for column in constant_columns(df):
        issues.append(Issue(
            f"constant:{column}", "constant", "structure", "low", column,
            f"'{column}' has the same value in every record", "A column that never changes carries no information.",
            0, pd.Series(False, index=df.index), [Fix("drop_column", "Drop the column", [Step("drop_column", column)])],
        ))

    if anomalies is not None and anomalies.ok and anomalies.count:
        issues.append(Issue(
            "anomalies", "anomalies", "review", "low", None,
            f"{_plural(anomalies.count, 'record has', 'records have')} an unusual combination of values",
            f"Flagged by Isolation Forest using {', '.join(anomalies.columns)}. "
            "The number follows the expected-anomalies setting, so review before removing.", anomalies.count,
            anomalies.mask, [Fix("remove", "Remove these records", [Step("remove_anomalies")])],
        ))

    return sorted(issues, key=lambda issue: (SEVERITY_RANK[issue.severity], -issue.count))


def health_score(df: pd.DataFrame, issues: list[Issue]) -> Health:
    """Share of records that pass every scored check, with a breakdown by dimension."""
    rows = len(df)
    failing_any = pd.Series(False, index=df.index)
    dimensions, affected = {}, {}
    for dimension in SCORED_DIMENSIONS:
        failing = pd.Series(False, index=df.index)
        for issue in issues:
            if issue.dimension == dimension:
                failing |= issue.mask.reindex(df.index, fill_value=False).astype(bool)
        affected[dimension] = int(failing.sum())
        dimensions[dimension] = float(100 * (1 - failing.mean())) if rows else 0.0
        failing_any |= failing
    clean = rows - int(failing_any.sum())
    score = int(100 * clean / rows) if rows else 0  # rounded down: 100 means every record is clean
    grade, label = next((grade, label) for threshold, grade, label in GRADES if score >= threshold)
    return Health(score, grade, label, dimensions, affected, clean, rows)


def selected_steps(issues: list[Issue], choices: dict[str, str]) -> list[Step]:
    """Steps for the fix chosen on each issue; ``choices`` maps issue id -> fix key."""
    steps: list[Step] = []
    for issue in issues:
        steps.extend(issue.steps_for(choices.get(issue.id, NO_FIX)))
    return steps
