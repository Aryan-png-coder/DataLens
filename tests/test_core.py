"""Tests for the DataLens analysis engine (no UI involved)."""

import numpy as np
import pandas as pd
import pytest

from datalens.anomaly import default_anomaly_columns, detect_anomalies
from datalens.loader import CSVLoadError, detect_delimiter, load_csv
from datalens.profiling import (
    column_summary,
    dataset_overview,
    detect_type_issues,
    numeric_stats,
    text_stats,
)
from datalens.quality import detect_outliers_iqr, duplicate_count, duplicate_rows, missing_summary


# ---------------------------------------------------------------- loader

def test_load_basic_csv():
    result = load_csv(b"a,b,c\n1,x,2.5\n2,y,3.5\n")
    assert result.df.shape == (2, 3)
    assert result.delimiter == ","
    assert list(result.df.columns) == ["a", "b", "c"]


@pytest.mark.parametrize("delimiter", [";", "\t", "|"])
def test_delimiter_is_detected(delimiter):
    text = delimiter.join(["a", "b", "c"]) + "\n" + delimiter.join(["1", "2", "3"]) + "\n"
    result = load_csv(text.encode())
    assert result.delimiter == delimiter
    assert result.df.shape == (1, 3)


def test_single_column_file_defaults_to_comma():
    assert detect_delimiter("value\n1\n2\n3\n") == ","
    assert load_csv(b"value\n1\n2\n3\n").df.shape == (3, 1)


def test_explicit_delimiter_overrides_detection():
    result = load_csv(b"a;b\n1;2\n", delimiter=";")
    assert result.df.shape == (1, 2)


def test_semicolon_file_with_decimal_commas_in_text():
    result = load_csv(b'name;note\n"a";"x, y, z"\n"b";"p, q"\n')
    assert result.delimiter == ";"
    assert result.df.shape == (2, 2)


def test_non_utf8_encoding_is_read():
    result = load_csv("name,city\nJosé,Málaga\n".encode("cp1252"))
    assert result.df.loc[0, "name"] == "José"


def test_utf8_bom_is_removed_from_header():
    result = load_csv(b"\xef\xbb\xbfid,v\n1,2\n")
    assert list(result.df.columns) == ["id", "v"]


def test_placeholders_and_blank_cells_become_missing():
    result = load_csv(b"a,b\n1,?\n2,   \n3,N/A\n4,ok\n")
    assert result.df["b"].isna().sum() == 3


def test_header_names_are_stripped_and_made_unique():
    result = load_csv(b" a ,a,b\n1,2,3\n")
    assert len(set(result.df.columns)) == 3
    assert result.df.columns[0] == "a"


@pytest.mark.parametrize("data", [b"", b"   \n  \n"])
def test_empty_file_is_rejected(data):
    with pytest.raises(CSVLoadError):
        load_csv(data)


def test_header_only_file_is_rejected():
    with pytest.raises(CSVLoadError, match="no data rows"):
        load_csv(b"a,b,c\n")


def test_binary_file_is_rejected():
    with pytest.raises(CSVLoadError):
        load_csv(b"PK\x03\x04\x00\x00\x00\x00binary\x00stuff")


def test_malformed_lines_are_skipped_with_a_note():
    result = load_csv(b"a,b\n1,2\n3,4,5,6\n7,8\n")
    assert len(result.df) == 2
    assert result.notes


def test_infinite_values_become_missing():
    result = load_csv(b"a,b\n1,1.5\n2,inf\n3,-inf\n4,2.5\n")
    assert result.df["b"].isna().sum() == 2
    assert result.df["a"].dtype.kind == "i"
    assert result.notes


# ---------------------------------------------------------------- profiling

@pytest.fixture
def people():
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 5],
            "age": [25.0, 30.0, np.nan, 40.0, 35.0, 35.0],
            "city": ["Pune", "Delhi", "Pune", None, "Pune", "Pune"],
        }
    )


def test_overview_counts(people):
    overview = dataset_overview(people)
    assert overview["rows"] == 6
    assert overview["columns"] == 3
    assert overview["numeric_columns"] == 2
    assert overview["text_columns"] == 1
    assert overview["missing_cells"] == 2
    assert overview["duplicate_rows"] == 1
    assert overview["missing_pct"] == pytest.approx(2 / 18 * 100)


def test_column_summary(people):
    summary = column_summary(people).set_index("Column")
    assert summary.loc["id", "Type"] == "Integer"
    assert summary.loc["age", "Type"] == "Decimal"
    assert summary.loc["city", "Type"] == "Text"
    assert summary.loc["age", "Missing"] == 1
    assert summary.loc["city", "Unique"] == 2


def test_numeric_and_text_stats(people):
    stats = numeric_stats(people).set_index("Column")
    assert stats.loc["age", "Count"] == 5
    assert stats.loc["age", "Median"] == 35.0
    text = text_stats(people).set_index("Column")
    assert text.loc["city", "Most common"] == "Pune"
    assert text.loc["city", "Frequency"] == 4


def test_stats_on_dataset_without_numeric_or_text_columns():
    assert numeric_stats(pd.DataFrame({"t": ["a", "b"]})).empty
    assert text_stats(pd.DataFrame({"n": [1, 2]})).empty


def test_type_issues_flag_mostly_numeric_text():
    df = pd.DataFrame({"amount": ["1", "2", " 3 ", "4", "5", "6", "7", "8", "9", "oops"], "name": list("abcdefghij")})
    issues = detect_type_issues(df)
    assert list(issues["Column"]) == ["amount"]
    assert issues.loc[0, "Numeric values"] == 9
    assert issues.loc[0, "Non-numeric values"] == 1
    assert "oops" in issues.loc[0, "Examples of non-numeric values"]


# ---------------------------------------------------------------- quality

def test_missing_summary_sorted_worst_first(people):
    summary = missing_summary(people)
    assert set(summary["Column"][:2]) == {"age", "city"}
    assert summary["Missing"].tolist() == [1, 1, 0]
    assert summary.loc[0, "Missing %"] == pytest.approx(16.67)


def test_duplicates(people):
    assert duplicate_count(people) == 1
    assert len(duplicate_rows(people)) == 2
    assert duplicate_rows(people.drop_duplicates()).empty


def test_duplicate_rows_with_missing_values_are_matched():
    df = pd.DataFrame({"a": [1, 1, 2], "b": [np.nan, np.nan, 3]})
    assert duplicate_count(df) == 1


def test_iqr_flags_known_outlier():
    df = pd.DataFrame({"v": [10, 11, 12, 13, 14, 15, 16, 17, 18, 500]})
    result = detect_outliers_iqr(df)
    row = result.summary.iloc[0]
    assert row["Q1"] == pytest.approx(12.25)
    assert row["Q3"] == pytest.approx(16.75)
    assert row["Lower bound"] == pytest.approx(12.25 - 1.5 * 4.5)
    assert row["Upper bound"] == pytest.approx(16.75 + 1.5 * 4.5)
    assert row["Outliers"] == 1
    assert result.mask["v"].tolist() == [False] * 9 + [True]
    assert result.row_count == 1


def test_iqr_multiplier_changes_sensitivity():
    df = pd.DataFrame({"v": list(range(1, 21)) + [40]})
    assert detect_outliers_iqr(df, k=1.5).row_count == 1
    assert detect_outliers_iqr(df, k=3.0).row_count == 0


def test_iqr_counts_rows_not_cells():
    df = pd.DataFrame({"a": list(range(10)) + [999], "b": list(range(10)) + [-999]})
    result = detect_outliers_iqr(df)
    assert int(result.summary["Outliers"].sum()) == 2
    assert result.row_count == 1


def test_iqr_skips_zero_spread_and_ignores_missing():
    df = pd.DataFrame({"flat": [0] * 9 + [7], "gap": [1.0, 2.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]})
    result = detect_outliers_iqr(df).summary.set_index("Column")
    assert result.loc["flat", "Outliers"] == 0
    assert "IQR is 0" in result.loc["flat", "Note"]
    assert result.loc["gap", "Outliers"] == 0


def test_iqr_without_numeric_columns():
    result = detect_outliers_iqr(pd.DataFrame({"t": ["a", "b", "c"]}))
    assert result.summary.empty
    assert result.row_count == 0
    assert len(result.row_mask) == 3


def test_iqr_rejects_bad_multiplier():
    with pytest.raises(ValueError):
        detect_outliers_iqr(pd.DataFrame({"v": [1, 2, 3, 4]}), k=0)


# ---------------------------------------------------------------- anomaly

@pytest.fixture
def clustered():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(0, 1, 300), "y": rng.normal(0, 1, 300)})
    df.loc[[5, 50, 150], ["x", "y"]] = [[9.0, -9.0], [-10.0, 10.0], [12.0, 12.0]]
    return df


def test_isolation_forest_finds_planted_anomalies(clustered):
    result = detect_anomalies(clustered, contamination=0.02)
    assert result.ok
    assert result.columns == ["x", "y"]
    assert result.mask.loc[[5, 50, 150]].all()
    assert result.count == pytest.approx(6, abs=2)
    assert result.scores.loc[[5, 50, 150]].min() > result.scores.median()


def test_isolation_forest_is_reproducible(clustered):
    first = detect_anomalies(clustered)
    second = detect_anomalies(clustered)
    assert first.mask.equals(second.mask)


def test_isolation_forest_handles_missing_values(clustered):
    clustered.loc[[1, 2, 3], "x"] = np.nan
    result = detect_anomalies(clustered)
    assert result.ok
    assert len(result.mask) == len(clustered)
    assert clustered["x"].isna().sum() == 3  # the input is not modified


def test_isolation_forest_keeps_a_custom_index(clustered):
    shifted = clustered.set_axis(range(1000, 1300))
    result = detect_anomalies(shifted, contamination=0.02)
    assert result.mask.index.equals(shifted.index)
    assert result.mask.loc[[1005, 1050, 1150]].all()


@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame({"t": ["a"] * 30}),  # no numeric columns
        pd.DataFrame({"v": [1.0, 2.0, 3.0]}),  # too few rows
        pd.DataFrame({"v": [4.0] * 30}),  # no variation
    ],
)
def test_isolation_forest_declines_gracefully(df):
    result = detect_anomalies(df)
    assert not result.ok
    assert result.count == 0
    assert len(result.mask) == len(df)


def test_isolation_forest_with_no_columns_selected(clustered):
    assert not detect_anomalies(clustered, columns=[]).ok


def test_isolation_forest_rejects_bad_contamination(clustered):
    with pytest.raises(ValueError):
        detect_anomalies(clustered, contamination=0)


def test_identifier_columns_are_left_out_by_default():
    df = pd.DataFrame({"id": range(100), "score": [1, 2, 3, 4, 5] * 20, "value": np.linspace(0, 1, 100)})
    assert default_anomaly_columns(df) == ["score", "value"]
