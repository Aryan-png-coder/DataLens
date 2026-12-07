"""CSV loading: encoding and delimiter detection with friendly errors."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from itertools import islice

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

# Placeholders that commonly mean "no value", on top of the ones pandas
# already recognises ("", "NA", "N/A", "NaN", "null", "None", ...).
EXTRA_NA_VALUES = ["?", "-", "--", "na", "Na", "none", "NONE", "Null", "missing", "Missing", "MISSING"]

DELIMITERS = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}


class CSVLoadError(ValueError):
    """Raised when a file cannot be read as a usable CSV table."""


@dataclass
class LoadResult:
    df: pd.DataFrame
    delimiter: str
    encoding: str
    notes: list[str] = field(default_factory=list)


def decode_bytes(data: bytes) -> tuple[str, str]:
    """Decode raw file bytes, returning (text, encoding used)."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        candidates = ["utf-16"]
    else:
        candidates = ["utf-8-sig", "cp1252"]
    for encoding in candidates:
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    # latin-1 maps every byte, so this never fails.
    return data.decode("latin-1"), "latin-1"


def detect_delimiter(text: str) -> str:
    """Pick the delimiter that splits the first rows most consistently."""
    sample = text[:65536]
    truncated = len(text) > len(sample)
    best, best_score = ",", (0.0, 0)
    for delimiter in DELIMITERS:
        try:
            rows = list(islice(csv.reader(io.StringIO(sample), delimiter=delimiter), 50))
        except csv.Error:
            continue
        if truncated and len(rows) > 1:
            rows = rows[:-1]  # the last sampled row may be cut mid-line
        rows = [row for row in rows if row]
        if not rows or len(rows[0]) < 2:
            continue
        width = len(rows[0])
        consistency = sum(len(row) == width for row in rows) / len(rows)
        score = (consistency, width)
        if consistency >= 0.5 and score > best_score:
            best, best_score = delimiter, score
    return best


def is_text_column(series: pd.Series) -> bool:
    """True for text-like columns on both pandas 2 (object) and pandas 3 (str)."""
    return bool(is_object_dtype(series) or is_string_dtype(series))


def _unique_names(names) -> list[str]:
    seen: dict[str, int] = {}
    result = []
    for position, raw in enumerate(names):
        name = str(raw).strip() or f"column_{position + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        seen.setdefault(name, 1)
        result.append(name)
    return result


def load_csv(data: bytes, delimiter: str | None = None) -> LoadResult:
    """Read CSV bytes into a DataFrame.

    ``delimiter=None`` auto-detects among comma, semicolon, tab and pipe.
    Raises :class:`CSVLoadError` with a readable message if the file is unusable.
    """
    if not data or not data.strip():
        raise CSVLoadError("The file is empty.")

    text, encoding = decode_bytes(data)
    if "\x00" in text[:65536]:
        raise CSVLoadError("This does not look like a text CSV file (it contains binary data).")

    sep = delimiter or detect_delimiter(text)
    notes: list[str] = []
    read_options = dict(sep=sep, na_values=EXTRA_NA_VALUES, keep_default_na=True)

    try:
        try:
            df = pd.read_csv(io.StringIO(text), **read_options)
        except pd.errors.ParserError:
            # Rows with too many fields: skip them rather than refusing the file.
            df = pd.read_csv(io.StringIO(text), engine="python", on_bad_lines="skip", **read_options)
            notes.append("Some malformed lines (wrong number of fields) were skipped while reading the file.")
    except pd.errors.EmptyDataError as exc:
        raise CSVLoadError("The file has no columns to read.") from exc
    except Exception as exc:  # any other parser failure
        raise CSVLoadError(f"Could not read the file as CSV: {exc}") from exc

    if df.shape[1] == 0:
        raise CSVLoadError("The file has no columns to read.")
    if len(df) == 0:
        raise CSVLoadError("The file has a header row but no data rows.")

    df.columns = _unique_names(df.columns)

    # Whitespace-only text cells are missing values in practice.
    for column in df.columns:
        series = df[column]
        if is_text_column(series):
            as_object = series.astype(object)
            blank = as_object.map(lambda value: isinstance(value, str) and value.strip() == "")
            if blank.any():
                df[column] = as_object.where(~blank, np.nan).astype(series.dtype)

    # Infinite numbers cannot be analysed; treat them as missing.
    decimals = df.select_dtypes(include="float")
    if not decimals.empty:
        infinite = np.isinf(decimals.to_numpy(dtype=float, na_value=np.nan))
        count = int(infinite.sum())
        if count:
            df[decimals.columns] = decimals.mask(infinite)
            notes.append(f"{count} infinite value(s) were treated as missing.")

    return LoadResult(df=df, delimiter=sep, encoding=encoding, notes=notes)
