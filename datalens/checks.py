"""Consistency and format checks: extra spaces, spelling variants, dates, emails, phones."""

from __future__ import annotations

import re
import warnings
from collections import defaultdict

import pandas as pd

from .profiling import numeric_columns, text_columns

DATE_PATTERN = re.compile(
    r"\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"
    r"(?:[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s?[APap][Mm])?(?:Z|[+-]\d{2}:?\d{2})?)?\s*"
)
DATE_SHARE = 0.9  # share of values that must read as dates
FORMAT_SHARE = 0.8  # share of values that must look like emails to treat a column as emails
EMAIL_NAME_HINTS = ("email", "e-mail", "e_mail")
PHONE_NAME_HINTS = ("phone", "mobile", "telephone", "contact_no", "contact_number", "cell_no")


def is_valid_email(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value.strip()) is not None


def is_valid_phone(value) -> bool:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    digits = re.sub(r"[\s\-().]", "", str(value))
    if digits.startswith("+"):
        digits = digits[1:]
    return digits.isdigit() and 7 <= len(digits) <= 15


def whitespace_columns(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Text columns with leading or trailing spaces: {column: mask of affected rows}."""
    found = {}
    for column in text_columns(df):
        mask = df[column].map(lambda value: isinstance(value, str) and value != value.strip()).astype(bool)
        if mask.any():
            found[column] = mask
    return found


def category_variants(df: pd.DataFrame, skip: set[str] = frozenset()) -> dict[str, tuple[dict[str, str], pd.Series]]:
    """Columns where one category is written several ways (case or spacing).

    Returns {column: (mapping of variant -> most common spelling, mask of rows to change)}.
    Free-text and identifier-like columns are ignored.
    """
    found = {}
    for column in text_columns(df):
        if column in skip:
            continue
        values = df[column].dropna().map(lambda value: value.strip() if isinstance(value, str) else None).dropna()
        values = values[values != ""]
        counts = values.value_counts()
        if counts.empty or len(counts) > max(20, 0.5 * len(values)):
            continue
        groups: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for variant, count in counts.items():
            groups[" ".join(variant.split()).casefold()].append((variant, int(count)))
        mapping: dict[str, str] = {}
        for variants in groups.values():
            if len(variants) > 1:
                canonical = sorted(variants, key=lambda item: (-item[1], item[0]))[0][0]
                mapping.update({variant: canonical for variant, _ in variants if variant != canonical})
        if mapping:
            mask = df[column].map(lambda value: isinstance(value, str) and value.strip() in mapping).astype(bool)
            found[column] = (mapping, mask)
    return found


def parse_dates(series: pd.Series, dayfirst: bool = False) -> pd.Series:
    """Parse text as dates using one consistent format; unreadable values become NaT."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(series, errors="coerce", dayfirst=dayfirst)


def date_columns(df: pd.DataFrame, skip: set[str] = frozenset()) -> dict[str, tuple[bool, pd.Series]]:
    """Text columns that hold dates: {column: (day comes first, mask of unreadable values)}."""
    found = {}
    for column in text_columns(df):
        if column in skip:
            continue
        present = df[column].dropna()
        if present.empty:
            continue
        sample = present.head(2000)
        looks_like_date = sample.map(lambda value: isinstance(value, str) and DATE_PATTERN.fullmatch(value) is not None)
        if looks_like_date.mean() < DATE_SHARE:
            continue
        month_first = parse_dates(present, dayfirst=False)
        day_first = parse_dates(present, dayfirst=True)
        dayfirst = bool(day_first.notna().sum() > month_first.notna().sum())
        parsed = day_first if dayfirst else month_first
        if parsed.notna().mean() < DATE_SHARE:
            continue
        unreadable = pd.Series(False, index=df.index)
        unreadable.loc[parsed.index[parsed.isna()]] = True
        found[column] = (dayfirst, unreadable)
    return found


def format_columns(df: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    """Email and phone columns with invalid entries: {column: (kind, mask of invalid rows)}."""
    found = {}
    text = set(text_columns(df))
    numeric = set(numeric_columns(df))
    for column in df.columns:
        present = df[column].dropna()
        if present.empty:
            continue
        name = str(column).lower()
        kind, valid = None, None
        if column in text:
            email_ok = present.map(is_valid_email)
            if any(hint in name for hint in EMAIL_NAME_HINTS) or email_ok.mean() >= FORMAT_SHARE:
                kind, valid = "email", email_ok
        if kind is None and (column in text or column in numeric) and any(hint in name for hint in PHONE_NAME_HINTS):
            kind, valid = "phone", present.map(is_valid_phone)
        if kind is None or valid.all():
            continue
        mask = pd.Series(False, index=df.index)
        mask.loc[valid.index[~valid.astype(bool)]] = True
        found[column] = (kind, mask)
    return found


def constant_columns(df: pd.DataFrame) -> list[str]:
    """Columns where every non-missing value is the same (and at least one value exists)."""
    if len(df) < 2:
        return []
    return [column for column in df.columns if df[column].nunique(dropna=True) == 1]
