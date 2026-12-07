"""End-to-end tests that run the real Streamlit app headlessly."""

import re
from pathlib import Path

import pandas as pd
import pytest

from datalens import charts
from datalens.analysis import analyse
from datalens.anomaly import default_anomaly_columns, detect_anomalies
from datalens.loader import load_csv
from datalens.profiling import numeric_columns
from datalens.quality import detect_outliers_iqr, missing_summary

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
SAMPLE = ROOT / "sample_data" / "sample_messy.csv"


def metric_values(app) -> dict:
    return {metric.label: metric.value for metric in app.metric}


def stat(app, label: str) -> str:
    """Value of a tile in the "Dataset at a glance" strip on the Overview tab."""
    html = "".join(element.proto.body for element in app.get("html"))
    match = re.search(rf'dl-stat-label">{re.escape(label)}</div><div class="dl-stat-value">([^<]*)<', html)
    assert match, f"no tile labelled {label!r}"
    return match.group(1)


def click(app, label: str):
    return next(button for button in app.button if button.label == label).click().run()


def with_sample():
    app = AppTest.from_file(APP, default_timeout=180).run()
    app.toggle(key="use_sample").set_value(True).run()
    return app


def test_landing_page_without_a_file():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert len(app.title) == 0
    assert [button.label for button in app.button] == ["Try the sample dataset"]
    assert len(app.metric) == 0


def test_landing_page_button_loads_the_sample():
    app = AppTest.from_file(APP, default_timeout=180).run()
    click(app, "Try the sample dataset")
    assert not app.exception
    assert stat(app, "Total records") == "1,000"


def test_sample_dataset_report():
    app = with_sample()
    assert not app.exception
    assert not app.error

    values = metric_values(app)
    assert stat(app, "Total records") == "1,000"
    assert stat(app, "Columns") == "11"
    assert stat(app, "Duplicate records") == "12"
    assert int(stat(app, "Missing values")) > 0
    assert int(stat(app, "Outlier records")) > 0
    assert int(stat(app, "Anomalies detected")) > 0
    assert 0 < int(values["Current score"]) < 100
    assert values["Score after selected fixes"] == values["Current score"]
    assert [tab.label.split(": ")[-1] for tab in app.tabs][:4] == ["Overview", "Issues", "Columns", "Explore"]
    assert len(app.segmented_control) == int(values["Fixes selected"].split(" of ")[1])


def test_settings_change_the_results():
    app = with_sample()
    default = metric_values(app)
    default_outliers, default_anomalies = int(stat(app, "Outlier records")), int(stat(app, "Anomalies detected"))

    app.slider[0].set_value(3.0)
    app.slider[1].set_value(10)
    app.run()
    assert not app.exception
    changed = metric_values(app)
    assert int(stat(app, "Outlier records")) < default_outliers
    assert int(stat(app, "Anomalies detected")) > default_anomalies
    assert int(changed["Current score"]) >= int(default["Current score"])


def test_recommended_fixes_then_export():
    app = with_sample()
    before = int(metric_values(app)["Current score"])

    click(app, "Select recommended fixes")
    assert not app.exception
    values = metric_values(app)
    assert int(values["Score after selected fixes"]) > before
    assert int(values["Health score"]) == int(values["Score after selected fixes"])
    assert not values["Fixes selected"].startswith("0 ")
    assert {button.label for button in app.download_button} == {
        "Cleaned data (.csv)", "Cleaning script (.py)", "Report (.html)",
    }

    click(app, "Continue to export")
    assert not app.exception
    assert app.session_state["view"].endswith("Export")

    click(app, "Clear all")
    assert not app.exception
    assert metric_values(app)["Fixes selected"].startswith("0 ")


def test_a_single_fix_can_be_chosen():
    app = with_sample()
    app.segmented_control(key="fix::duplicates").set_value("remove").run()
    assert not app.exception
    values = metric_values(app)
    assert values["Fixes selected"].startswith("1 ")
    assert values["Records"] == "988"
    assert values["Duplicate records"] == "0"  # the "after" figure on the export tab comes last


def test_every_fix_option_runs_without_error():
    app = with_sample()
    df = load_csv(SAMPLE.read_bytes()).df
    issues = analyse(df, anomaly_columns=default_anomaly_columns(df)).issues
    assert len(issues) == len(app.segmented_control)
    for issue in issues:  # the last fix on every issue: removals, clearing, capping
        app.segmented_control(key=f"fix::{issue.id}").set_value(issue.fixes[-1].key)
    app.run()
    assert metric_values(app)["Fixes selected"].startswith(f"{len(issues)} of")
    assert not app.exception
    assert not app.error


def test_anomaly_columns_can_be_cleared():
    app = with_sample()
    app.multiselect(key="anomaly_columns").set_value([]).run()
    assert not app.exception
    assert stat(app, "Anomalies detected") == "-"


def test_charts_build_for_the_sample():
    df = load_csv(SAMPLE.read_bytes()).df
    numeric = numeric_columns(df)
    outliers = detect_outliers_iqr(df)
    anomalies = detect_anomalies(df)

    assert len(charts.missing_bar(missing_summary(df)).data) == 1
    assert len(charts.outlier_bar(outliers.summary).data) == 1
    bounds = outliers.summary.set_index("Column").loc["salary"]
    assert charts.distribution_with_bounds(df["salary"], bounds["Lower bound"], bounds["Upper bound"]).data
    corr = charts.correlation_matrix(df, numeric)
    assert corr.shape[0] == corr.shape[1] >= 2
    assert charts.correlation_heatmap(corr).data
    assert charts.correlation_heatmap(corr, dark=True).data
    scatter = charts.anomaly_scatter(df, "age", "salary", anomalies.mask)
    assert {trace.name for trace in scatter.data} == {"Normal", "Anomaly"}
    assert charts.anomaly_scatter(df, "age", "age", anomalies.mask).data


def test_mini_distribution_handles_every_column_type():
    assert sum(charts.mini_distribution(pd.Series([1.0, 2.0, 2.5, 9.0, None]))) == 4
    assert charts.mini_distribution(pd.Series(["a", "a", "b"])) == [2, 1]
    assert charts.mini_distribution(pd.Series([5, 5, 5])) == [3]
    assert charts.mini_distribution(pd.Series([True, False, True])) == [2, 1]
    assert sum(charts.mini_distribution(pd.to_datetime(pd.Series(["2024-01-01", "2024-06-01"])))) == 2
    assert charts.mini_distribution(pd.Series([None, None], dtype=object)) == []


def test_correlation_needs_two_varying_columns():
    df = pd.DataFrame({"a": [1, 2, 3], "constant": [5, 5, 5]})
    assert charts.correlation_matrix(df, ["a", "constant"]).empty
