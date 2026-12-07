"""Tests for the extra checks, the issue list, the health score, the cleaning recipe and its exports."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datalens.analysis import analyse
from datalens.anomaly import default_anomaly_columns, detect_anomalies, explain_anomalies
from datalens.checks import (
    category_variants,
    constant_columns,
    date_columns,
    format_columns,
    is_valid_email,
    is_valid_phone,
    whitespace_columns,
)
from datalens.issues import NO_FIX, build_issues, health_score, selected_steps
from datalens.loader import load_csv
from datalens.quality import detect_outliers_iqr
from datalens.recipe import Step, apply_recipe, build_script, normalise
from datalens.report import build_html_report

SAMPLE = Path(__file__).resolve().parents[1] / "sample_data" / "sample_messy.csv"


def issues_for(df: pd.DataFrame) -> dict:
    return {issue.id: issue for issue in build_issues(df, detect_outliers_iqr(df))}


# ---------------------------------------------------------------- checks

def test_whitespace_columns():
    df = pd.DataFrame({"city": ["Pune", " Delhi", "Agra ", None], "n": [1, 2, 3, 4]})
    found = whitespace_columns(df)
    assert list(found) == ["city"]
    assert found["city"].tolist() == [False, True, True, False]


def test_category_variants_map_to_the_most_common_spelling():
    df = pd.DataFrame({"city": ["Pune", "Pune", "pune", "PUNE ", "Delhi", "New  Delhi", "New Delhi", "New Delhi"]})
    mapping, mask = category_variants(df)["city"]
    assert mapping == {"pune": "Pune", "PUNE": "Pune", "New  Delhi": "New Delhi"}
    assert mask.tolist() == [False, False, True, True, False, True, False, False]


def test_category_variants_ignore_free_text():
    df = pd.DataFrame({"note": [f"comment {i}" for i in range(60)] + ["Comment 1"]})
    assert category_variants(df) == {}


def test_date_columns_detect_text_dates_and_unreadable_values():
    df = pd.DataFrame({"when": ["2024-01-05", "2024-02-10", "2024-03-15"] * 4 + ["not a date"], "name": list("abcdefghijklm")})
    dayfirst, unreadable = date_columns(df)["when"]
    assert dayfirst is False
    assert int(unreadable.sum()) == 1 and bool(unreadable.iloc[-1])
    assert "name" not in date_columns(df)


def test_date_columns_detect_day_first_dates():
    df = pd.DataFrame({"when": ["05/04/2024", "25/01/2024", "13/02/2024", "31/03/2024"]})
    dayfirst, unreadable = date_columns(df)["when"]
    assert dayfirst is True
    assert not unreadable.any()
    converted = apply_recipe(df, [Step("to_date", "when", {"dayfirst": dayfirst})]).df["when"]
    assert converted.dt.month.tolist() == [4, 1, 2, 3]


@pytest.mark.parametrize(
    "value, expected",
    [("a@b.co", True), (" a@b.co ", True), ("a@b", False), ("a b@c.com", False), ("@b.co", False), (None, False)],
)
def test_is_valid_email(value, expected):
    assert is_valid_email(value) is expected


@pytest.mark.parametrize(
    "value, expected",
    [("+91 98765 43210", True), ("(020) 555-0199", True), (9876543210, True), (9876543210.0, True),
     ("12345", False), ("98765abc10", False)],
)
def test_is_valid_phone(value, expected):
    assert is_valid_phone(value) is expected


def test_format_columns_find_invalid_emails_and_phones():
    df = pd.DataFrame(
        {
            "email": ["a@x.com", "b@x.com", "broken", "c@x.com", "d@x.com"],
            "phone": [9876543210, 9876543211, 123, 9876543212, 9876543213],
            "name": ["a", "b", "c", "d", "e"],
        }
    )
    found = format_columns(df)
    assert found["email"][0] == "email" and found["email"][1].tolist() == [False, False, True, False, False]
    assert found["phone"][0] == "phone" and int(found["phone"][1].sum()) == 1
    assert "name" not in found


def test_constant_columns():
    df = pd.DataFrame({"same": ["x", "x", None], "varies": [1, 2, 3], "empty": [None, None, None]})
    assert constant_columns(df) == ["same"]


# ---------------------------------------------------------------- issues and score

@pytest.fixture
def messy():
    return pd.DataFrame(
        {
            "amount": [10.0, 12.0, 11.0, 13.0, 12.0, 11.0, 10.0, 13.0, 900.0, np.nan, 12.0, 12.0],
            "units": [1, 2, 3, 2, 1, 3, 2, 1, 2, 3, 2, 2],
            "city": ["Pune", " Delhi ", "Pune", None, "pune", "Delhi", "Pune", "Pune", "Delhi", "Pune", "Agra", "Agra"],
            "code": ["1", "2", "3", "4", "5", "6", "7", "8", "9", "bad", "11", "11"],
        }
    )


def test_issues_cover_every_problem(messy):
    issues = issues_for(messy)
    assert set(issues) == {
        "duplicates", "missing:amount", "missing:city", "type:code", "spaces:city", "category:city", "outliers:amount",
    }
    assert issues["duplicates"].count == 1
    assert issues["missing:amount"].recommended == "fill_median"
    assert issues["missing:city"].recommended == "fill_mode"
    assert issues["type:code"].count == 1
    assert issues["outliers:amount"].recommended == NO_FIX


def test_issues_are_ranked_by_severity():
    df = pd.DataFrame({"a": [1.0] + [np.nan] * 9, "b": [1.0] * 9 + [np.nan], "c": range(10)})
    issues = build_issues(df, detect_outliers_iqr(df))
    assert [issue.id for issue in issues][:2] == ["missing:a", "missing:b"]
    assert issues[0].severity == "high"
    assert issues[0].recommended == "drop_column"  # 90% missing


def test_empty_and_constant_columns_are_reported():
    df = pd.DataFrame({"empty": [np.nan] * 5, "same": ["x"] * 5, "n": [1, 2, 3, 4, 5]})
    issues = issues_for(df)
    assert issues["missing:empty"].recommended == "drop_column"
    assert issues["constant:same"].dimension == "structure"


def test_health_score_counts_clean_records(messy):
    issues = build_issues(messy, detect_outliers_iqr(messy))
    health = health_score(messy, issues)
    # Affected rows: 1 (spaces), 3 (missing city), 4 (case), 8 (outlier), 9 (missing amount, bad code), 11 (duplicate).
    assert health.clean_rows == 6
    assert health.score == 50
    assert health.grade == "D"
    assert health.affected == {"completeness": 2, "uniqueness": 1, "consistency": 3, "validity": 1}
    assert health.dimensions["uniqueness"] == pytest.approx(100 * 11 / 12)


def test_health_score_of_clean_data_is_100():
    df = pd.DataFrame({"a": range(20), "b": [f"k{i}" for i in range(20)]})
    health = health_score(df, build_issues(df, detect_outliers_iqr(df)))
    assert (health.score, health.grade, health.clean_rows) == (100, "A", 20)


def test_anomalies_are_listed_but_not_scored():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(0, 1, 200), "y": rng.normal(0, 1, 200)})
    outliers = detect_outliers_iqr(df, k=10)
    anomalies = detect_anomalies(df, contamination=0.05)
    issues = build_issues(df, outliers, anomalies)
    assert [issue.id for issue in issues] == ["anomalies"]
    assert health_score(df, issues).score == 100


# ---------------------------------------------------------------- recipe

def test_no_steps_changes_nothing(messy):
    result = apply_recipe(messy, [])
    pd.testing.assert_frame_equal(result.df, messy)
    assert result.log == [] and result.removed_rows.empty and result.changed_cells.empty


def test_recipe_never_modifies_the_input(messy):
    snapshot = messy.copy(deep=True)
    issues = build_issues(messy, detect_outliers_iqr(messy))
    apply_recipe(messy, selected_steps(issues, {issue.id: issue.fixes[0].key for issue in issues}))
    pd.testing.assert_frame_equal(messy, snapshot)


def test_steps_run_in_a_fixed_order_and_repeats_are_dropped():
    steps = [Step("fill_missing", "a", {"strategy": "median"}), Step("drop_duplicates"), Step("trim", "a"),
             Step("drop_duplicates")]
    assert [step.action for step in normalise(steps)] == ["trim", "drop_duplicates", "fill_missing"]
    with pytest.raises(ValueError):
        normalise([Step("explode")])


def test_trim_then_merge_then_deduplicate(messy):
    steps = [Step("drop_duplicates"), Step("merge_categories", "city", {"mapping": {"pune": "Pune"}}), Step("trim", "city")]
    result = apply_recipe(messy, steps)
    assert set(result.df["city"].dropna()) == {"Pune", "Delhi", "Agra"}
    assert len(result.df) == 11
    assert result.df.index.tolist() == list(range(11))
    assert len(result.removed_rows) == 1


def test_convert_text_to_numbers(messy):
    result = apply_recipe(messy, [Step("to_number", "code")])
    assert result.df["code"].dtype.kind == "f"
    assert result.df["code"].isna().sum() == 1
    assert "1 non-numeric entry became missing" in result.log[0]
    assert result.changed_cells.set_index("Column").loc["code", "Cells changed"] == 1


def test_convert_text_to_dates():
    df = pd.DataFrame({"when": ["2024-01-05", "2024-02-10", "oops"]})
    result = apply_recipe(df, [Step("to_date", "when", {"dayfirst": False})])
    assert result.df["when"].dtype.kind == "M"
    assert result.df["when"].isna().sum() == 1


@pytest.mark.parametrize("strategy, expected", [("median", 12.0), ("mean", 1016 / 11), ("zero", 0.0)])
def test_fill_missing_numbers(messy, strategy, expected):
    result = apply_recipe(messy, [Step("fill_missing", "amount", {"strategy": strategy})])
    assert result.df.loc[9, "amount"] == pytest.approx(expected)


@pytest.mark.parametrize("strategy, expected", [("mode", "Pune"), ("unknown", "Unknown")])
def test_fill_missing_text(messy, strategy, expected):
    result = apply_recipe(messy, [Step("fill_missing", "city", {"strategy": strategy})])
    assert result.df.loc[3, "city"] == expected


def test_fill_is_skipped_when_it_cannot_apply(messy):
    result = apply_recipe(messy, [Step("fill_missing", "city", {"strategy": "median"})])
    assert result.df["city"].isna().sum() == 1
    assert "Skipped" in result.log[0]


def test_cap_and_remove_outliers(messy):
    bounds = {"lower": 8.0, "upper": 15.0}
    capped = apply_recipe(messy, [Step("cap_outliers", "amount", bounds)])
    assert capped.df["amount"].max() == 15.0 and len(capped.df) == 12
    removed = apply_recipe(messy, [Step("remove_outliers", "amount", bounds)])
    assert 900.0 not in removed.df["amount"].tolist() and len(removed.df) == 11
    assert removed.df["amount"].isna().sum() == 1  # missing values are not outliers


def test_integer_columns_stay_whole_when_capped():
    df = pd.DataFrame({"n": [10, 11, 12, 13, 14, 15, 16, 17, 18, 500]})
    issue = issues_for(df)["outliers:n"]
    result = apply_recipe(df, issue.steps_for("cap"))
    assert result.df["n"].dtype.kind == "i"
    assert result.df["n"].max() == 23  # floor(16.75 + 1.5 * 4.5)


def test_drop_rows_drop_column_and_clear_invalid():
    df = pd.DataFrame({"email": ["a@x.com", "bad", None, "b@x.com"], "junk": [1, 1, 1, 1], "v": [1.0, 2.0, 3.0, np.nan]})
    result = apply_recipe(
        df,
        [Step("drop_missing_rows", "v"), Step("drop_column", "junk"), Step("invalid_to_missing", "email", {"kind": "email"})],
    )
    assert list(result.df.columns) == ["email", "v"]
    assert result.removed_columns == ["junk"]
    assert len(result.df) == 3
    assert result.df["email"].tolist()[0] == "a@x.com" and result.df["email"].isna().sum() == 2


def test_steps_for_a_dropped_column_are_skipped(messy):
    result = apply_recipe(messy, [Step("drop_column", "amount"), Step("fill_missing", "amount", {"strategy": "median"})])
    assert "amount" not in result.df.columns
    assert "Skipped" in result.log[1]


def test_remove_anomalies_needs_a_mask(messy):
    with pytest.raises(ValueError):
        apply_recipe(messy, [Step("remove_anomalies")])
    mask = pd.Series(False, index=messy.index)
    mask.loc[[0, 8]] = True
    assert len(apply_recipe(messy, [Step("remove_anomalies")], anomaly_mask=mask).df) == 10


def test_recommended_fixes_raise_the_score(messy):
    before = analyse(messy, contamination=None)
    steps = selected_steps(before.issues, {issue.id: issue.recommended for issue in before.issues})
    after = analyse(apply_recipe(messy, steps).df, contamination=None)
    assert after.health.score > before.health.score
    assert after.health.affected["uniqueness"] == 0 and after.health.affected["consistency"] == 0


# ---------------------------------------------------------------- sample dataset, script and report

@pytest.fixture(scope="module")
def sample():
    loaded = load_csv(SAMPLE.read_bytes())
    analysis = analyse(loaded.df, anomaly_columns=default_anomaly_columns(loaded.df))
    return loaded, analysis


def test_sample_dataset_issues(sample):
    _, analysis = sample
    ids = {issue.id for issue in analysis.issues}
    assert {"duplicates", "type:bonus_pct", "date:join_date", "email:email", "spaces:city", "category:city",
            "missing:salary", "outliers:salary", "anomalies"} <= ids
    assert 0 < analysis.health.score < 100


@pytest.mark.parametrize("which", ["recommended", "everything"])
def test_exported_script_reproduces_the_cleaning(sample, tmp_path, which):
    loaded, analysis = sample
    if which == "recommended":
        choices = {issue.id: issue.recommended for issue in analysis.issues}
    else:  # the last fix offered on every issue: removals, clearing, capping
        choices = {issue.id: issue.fixes[-1].key for issue in analysis.issues}
    steps = selected_steps(analysis.issues, choices)
    expected = apply_recipe(loaded.df, steps, anomaly_mask=analysis.anomalies.mask).df

    (tmp_path / "sample_messy.csv").write_bytes(SAMPLE.read_bytes())
    script = build_script(steps, "sample_messy.csv", loaded.delimiter, loaded.encoding, 0.05, analysis.anomalies.columns)
    (tmp_path / "clean.py").write_text(script, encoding="utf-8")
    run = subprocess.run([sys.executable, "clean.py"], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr

    produced = (tmp_path / "sample_messy_cleaned.csv").read_text(encoding="utf-8")
    assert produced == expected.to_csv(index=False, lineterminator="\n")


def test_anomaly_explanations_name_the_planted_columns(sample):
    loaded, analysis = sample
    df = loaded.df
    drivers = explain_anomalies(df, analysis.anomalies)
    assert drivers.index.equals(analysis.anomalies.mask[analysis.anomalies.mask].index)
    planted = df[(df["age"] == 22) & (df["years_experience"] == 34)].index.intersection(drivers.index)
    assert len(planted) >= 5
    assert all("years_experience" in drivers[row] or "age" in drivers[row] for row in planted)
    extreme = df["salary"].idxmax()
    assert drivers[extreme].startswith("salary")


def test_html_report(sample):
    loaded, analysis = sample
    steps = selected_steps(analysis.issues, {issue.id: issue.recommended for issue in analysis.issues})
    result = apply_recipe(loaded.df, steps, anomaly_mask=analysis.anomalies.mask)
    after = analyse(result.df, contamination=None)
    html = build_html_report("sample <messy>.csv", analysis, 1.5, 0.05, cleaned=after, cleaning_log=result.log)
    assert html.startswith("<!DOCTYPE html>")
    assert "sample &lt;messy&gt;.csv" in html and "<messy>" not in html
    assert f">{analysis.health.score}<" in html and f">{after.health.score}<" in html
    assert "Fixes applied" in html and "duplicate record" in html
