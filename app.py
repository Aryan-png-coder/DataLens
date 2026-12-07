"""DataLens - AI-powered CSV health checker.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from datalens import charts, style
from datalens.analysis import Analysis, analyse
from datalens.anomaly import AnomalyResult, default_anomaly_columns, explain_anomalies
from datalens.issues import DIMENSION_HELP, NO_FIX, SCORED_DIMENSIONS, Issue, selected_steps
from datalens.loader import DELIMITERS, CSVLoadError, LoadResult, load_csv
from datalens.profiling import numeric_columns
from datalens.recipe import CleanResult, Step, apply_recipe, build_script, normalise
from datalens.report import build_html_report

SAMPLE_PATH = Path(__file__).parent / "sample_data" / "sample_messy.csv"
MAX_TABLE_ROWS = 500
MAX_ISSUE_CARDS = 50
MAX_COLUMN_CARDS = 60
SCORE_LABEL = "Anomaly score"

VIEW_OVERVIEW = ":material/speed: Overview"
VIEW_ISSUES = ":material/fact_check: Issues"
VIEW_COLUMNS = ":material/view_column: Columns"
VIEW_EXPLORE = ":material/insights: Explore"
VIEW_EXPORT = ":material/download: Export"

SEVERITY_BADGES = {
    "high": ("High", ":material/error:", "red"),
    "medium": ("Medium", ":material/warning:", "orange"),
    "low": ("Low", ":material/info:", "blue"),
}
st.set_page_config(page_title="DataLens | CSV Health Checker", page_icon=":material/query_stats:", layout="wide")
st.html(style.STYLE)


# ------------------------------------------------------------------ cached work

@st.cache_data(show_spinner="Reading the file...")
def cached_load(data: bytes, delimiter: str | None) -> LoadResult:
    return load_csv(data, delimiter=delimiter)


@st.cache_data(show_spinner="Analysing the data...")
def cached_analysis(
    df: pd.DataFrame, iqr_k: float, contamination: float | None, anomaly_columns: tuple[str, ...] | None
) -> Analysis:
    columns = None if anomaly_columns is None else list(anomaly_columns)
    return analyse(df, iqr_k=iqr_k, contamination=contamination, anomaly_columns=columns)


@st.cache_data(show_spinner="Applying the selected fixes...")
def cached_clean(df: pd.DataFrame, recipe_key: str, _steps: list[Step], _anomaly_mask: pd.Series) -> CleanResult:
    return apply_recipe(df, _steps, anomaly_mask=_anomaly_mask)


@st.cache_data(show_spinner="Explaining the anomalies...")
def cached_explanations(df: pd.DataFrame, anomaly_key: str, _result: AnomalyResult) -> pd.Series:
    return explain_anomalies(df, _result)


# ------------------------------------------------------------------ small helpers

def md(text: str) -> str:
    """Escape characters that Markdown would treat as formatting."""
    return re.sub(r"([\\`*_\[\]$~#|<>:])", r"\\\1", str(text))


def show_table(df: pd.DataFrame, alt: str, hide_index: bool = True) -> None:
    st.dataframe(df, hide_index=hide_index, alt=alt)


def show_rows(df: pd.DataFrame, what: str) -> None:
    """Show data rows, limited so very large results stay responsive."""
    if len(df) > MAX_TABLE_ROWS:
        st.caption(f"Showing the first {MAX_TABLE_ROWS:,} of {len(df):,} {what}.")
    show_table(df.head(MAX_TABLE_ROWS), alt=what.capitalize(), hide_index=False)


def show_chart(fig, alt: str) -> None:
    st.plotly_chart(fig, alt=alt, config={"displayModeBar": False})


def select(label: str, options: list[str], key: str, index: int = 0) -> str:
    """Selectbox that falls back to its default when the remembered choice is gone."""
    if st.session_state.get(key) not in options:
        st.session_state.pop(key, None)
    return st.selectbox(label, options, index=min(index, len(options) - 1), key=key)


def is_dark_theme() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def fix_key(issue_id: str) -> str:
    return f"fix::{issue_id}"


def set_state(pairs: list[tuple[str, str]]) -> None:
    for key, value in pairs:
        st.session_state[key] = value


def go_to(view: str) -> None:
    st.session_state["view"] = view


def use_sample_dataset() -> None:
    st.session_state["use_sample"] = True


def severity_badge(severity: str) -> None:
    label, icon, color = SEVERITY_BADGES[severity]
    st.badge(label, icon=icon, color=color)


def signed(value: int) -> str | None:
    return f"{value:+,}" if value else None


# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.html(style.SIDEBAR_BRAND)

    uploaded = st.file_uploader("CSV file", type=["csv", "tsv", "txt"])
    use_sample = False
    if SAMPLE_PATH.exists():
        use_sample = st.toggle(
            "Use the sample dataset",
            key="use_sample",
            disabled=uploaded is not None,
            help="1,000 employee records with deliberate quality issues.",
        )

    st.subheader("Settings")
    delimiter_choice = st.selectbox(
        "Column separator",
        ["Auto-detect", "Comma ( , )", "Semicolon ( ; )", "Tab", "Pipe ( | )"],
        help="Change this only if the columns are split incorrectly.",
    )
    delimiter = {"Comma ( , )": ",", "Semicolon ( ; )": ";", "Tab": "\t", "Pipe ( | )": "|"}.get(delimiter_choice)
    iqr_k = st.slider(
        "Outlier sensitivity (IQR multiplier)",
        min_value=1.0,
        max_value=3.0,
        value=1.5,
        step=0.5,
        help="Values beyond Q1 - k x IQR or Q3 + k x IQR are flagged. 1.5 is standard; "
        "3.0 flags only extreme values.",
    )
    contamination_pct = st.slider(
        "Expected anomalies (%)",
        min_value=1,
        max_value=20,
        value=5,
        help="The share of records Isolation Forest flags as most unusual.",
    )
    contamination = contamination_pct / 100


# ------------------------------------------------------------------ load data

if uploaded is not None:
    raw_bytes, dataset_name = uploaded.getvalue(), uploaded.name
elif use_sample:
    raw_bytes, dataset_name = SAMPLE_PATH.read_bytes(), SAMPLE_PATH.name
else:
    raw_bytes, dataset_name = None, ""

if raw_bytes is None:
    text_column, preview_column = st.columns([11, 9], gap="large", vertical_alignment="center")
    with text_column:
        st.html(style.HERO_TEXT)
        if SAMPLE_PATH.exists():
            st.button("Try the sample dataset", type="primary", icon=":material/play_arrow:",
                      on_click=use_sample_dataset, key="cta_sample")
            st.html(style.HERO_NOTE)
        st.caption("Or upload your own CSV file in the sidebar.")
    with preview_column:
        st.html(style.HERO_PREVIEW)
    st.html(style.FEATURES)
    st.stop()

try:
    loaded = cached_load(raw_bytes, delimiter)
except CSVLoadError as error:
    st.error(str(error), title=f"Could not load {dataset_name}", icon=":material/error:")
    st.caption("Check that the file is a CSV, or try a different column separator in the sidebar.")
    st.stop()

df = loaded.df
stem = Path(dataset_name).stem

# Reset per-dataset state when a different file (or separator) is loaded.
dataset_key = f"{hashlib.md5(raw_bytes).hexdigest()}|{delimiter}"
if st.session_state.get("dataset_key") != dataset_key:
    stale = [key for key in st.session_state if str(key).startswith("fix::")]
    for key in [*stale, "outlier_column", "anomaly_x", "anomaly_y", "view"]:
        st.session_state.pop(key, None)
    st.session_state["dataset_key"] = dataset_key
    st.session_state["anomaly_columns"] = default_anomaly_columns(df)
if "anomaly_columns" not in st.session_state:
    st.session_state["anomaly_columns"] = default_anomaly_columns(df)

# ------------------------------------------------------------------ analysis

numeric = numeric_columns(df)
anomaly_columns = [column for column in st.session_state["anomaly_columns"] if column in numeric]
analysis = cached_analysis(df, iqr_k, contamination, tuple(anomaly_columns))
overview, health, issues = analysis.overview, analysis.health, analysis.issues
outliers, anomalies = analysis.outliers, analysis.anomalies

# The fix chosen on each issue card. Unknown or outdated choices fall back to "leave as is".
for issue in issues:
    valid = {NO_FIX, *(fix.key for fix in issue.fixes)}
    if st.session_state.get(fix_key(issue.id)) not in valid:
        st.session_state[fix_key(issue.id)] = NO_FIX
choices = {issue.id: st.session_state[fix_key(issue.id)] for issue in issues}
steps = normalise(selected_steps(issues, choices))
fix_count = sum(choice != NO_FIX for choice in choices.values())

cleaned: CleanResult | None = None
after: Analysis | None = None
if steps:
    recipe_key = f"{steps!r}|{contamination}|{anomaly_columns}"
    cleaned = cached_clean(df, recipe_key, steps, anomalies.mask)
    after = cached_analysis(cleaned.df, iqr_k, None, None)

# ------------------------------------------------------------------ header

with st.container(key="report_head"):
    st.title("Data health report")
    st.caption(
        f"**{md(dataset_name)}** · {overview['rows']:,} records · {overview['columns']:,} columns · "
        f"separator: {DELIMITERS.get(loaded.delimiter, loaded.delimiter)} · encoding: {loaded.encoding}"
    )
for note in loaded.notes:
    st.warning(note, icon=":material/warning:")

tab_overview, tab_issues, tab_columns, tab_explore, tab_export = st.tabs(
    [VIEW_OVERVIEW, VIEW_ISSUES, VIEW_COLUMNS, VIEW_EXPLORE, VIEW_EXPORT], key="view", on_change="rerun"
)

# ------------------------------------------------------------------ overview

with tab_overview:
    score_column, breakdown_column = st.columns([2, 3], gap="medium")
    with score_column:
        st.html(style.score_card(health.score, health.grade, health.label, health.clean_rows, health.rows))
    with breakdown_column:
        st.html(
            style.dimension_cards(health.dimensions, health.affected, DIMENSION_HELP)
            + '<p class="dl-caption">The health score is the share of records that pass all four checks.</p>'
        )

    st.html(
        style.section("Dataset at a glance")
        + style.stat_tiles(
            [
                ("table_rows", "#14b8a6", "Total records", f"{overview['rows']:,}", "rows in the file"),
                ("view_column", "#4f8cff", "Columns", f"{overview['columns']:,}",
                 f"{overview['numeric_columns']} numeric, {overview['text_columns']} text"),
                ("blur_on", "#7c5cff", "Missing values", f"{overview['missing_cells']:,}",
                 f"{overview['missing_pct']:.2f}% of all cells"),
                ("content_copy", "#f5a524", "Duplicate records", f"{overview['duplicate_rows']:,}", "exact repeats"),
                ("scatter_plot", "#f0629a", "Outlier records", f"{outliers.row_count:,}", f"IQR multiplier {iqr_k:g}"),
                ("radar", "#ef5350", "Anomalies detected", f"{anomalies.count:,}" if anomalies.ok else "-",
                 "Isolation Forest" if anomalies.ok else "not run"),
            ]
        )
    )
    st.html(style.section("Top issues"))
    if not issues:
        st.success("No issues were found in this dataset.", icon=":material/check_circle:")
    else:
        for issue in issues[:3]:
            with st.container(horizontal=True, vertical_alignment="center"):
                severity_badge(issue.severity)
                st.markdown(f"**{md(issue.title)}**")
        st.button(
            f"Review all {len(issues)} issues", type="primary", icon=":material/arrow_forward:",
            on_click=go_to, args=(VIEW_ISSUES,), key="cta_review",
        )

# ------------------------------------------------------------------ issues

with tab_issues:
    if not issues:
        st.success("No issues were found in this dataset.", icon=":material/check_circle:")
    else:
        projected = after.health.score if after else health.score
        for column, (label, value, delta) in zip(
            st.columns(3, border=True),
            [
                ("Current score", f"{health.score}", None),
                ("Score after selected fixes", f"{projected}", signed(projected - health.score)),
                ("Fixes selected", f"{fix_count} of {len(issues)}", None),
            ],
        ):
            column.metric(label, value, delta=delta)

        with st.container(horizontal=True, vertical_alignment="center"):
            recommended = [(fix_key(issue.id), issue.recommended) for issue in issues if issue.recommended != NO_FIX]
            st.button("Select recommended fixes", icon=":material/auto_fix_high:", on_click=set_state,
                      args=(recommended,), disabled=not recommended)
            st.button("Clear all", icon=":material/restart_alt:", on_click=set_state,
                      args=([(fix_key(issue.id), NO_FIX) for issue in issues],), disabled=fix_count == 0)
            st.button("Continue to export", type="primary", icon=":material/arrow_forward:", on_click=go_to,
                      args=(VIEW_EXPORT,), disabled=fix_count == 0, key="cta_export")
        st.caption("Recommended fixes are safe repairs. Outliers and anomalies are left for you to judge.")

        if len(issues) > MAX_ISSUE_CARDS:
            st.caption(f"Showing the {MAX_ISSUE_CARDS} most serious of {len(issues)} issues.")
        for position, issue in enumerate(issues[:MAX_ISSUE_CARDS]):
            with st.container(border=True, key=f"card_issue_{issue.severity}_{position}"):
                with st.container(horizontal=True, vertical_alignment="center"):
                    severity_badge(issue.severity)
                    st.markdown(f"**{md(issue.title)}**")
                st.caption(md(issue.detail))
                labels = {NO_FIX: "Leave as is"}
                labels.update({fix.key: fix.label + (" (recommended)" if fix.recommended else "") for fix in issue.fixes})
                st.segmented_control(
                    f"Fix for: {issue.title}",
                    list(labels),
                    format_func=labels.get,
                    key=fix_key(issue.id),
                    required=True,
                    label_visibility="collapsed",
                )
                if issue.count:
                    with st.expander(f"Show affected records ({issue.count:,})"):
                        affected = df[issue.mask]
                        if len(affected) > 10:
                            st.caption("First 10 shown.")
                        show_table(affected.head(10), alt=f"Records affected by: {issue.title}", hide_index=False)

# ------------------------------------------------------------------ columns

with tab_columns:
    issues_by_column: dict[str, int] = {}
    for issue in issues:
        if issue.column is not None:
            issues_by_column[issue.column] = issues_by_column.get(issue.column, 0) + 1
    st.caption(
        f"{overview['numeric_columns']} numeric · {overview['text_columns']} text"
        + (f" · {overview['other_columns']} other" if overview["other_columns"] else "")
        + ". Each card shows how complete the column is and the shape of its values."
    )
    if len(df.columns) > MAX_COLUMN_CARDS:
        st.caption(f"Showing the first {MAX_COLUMN_CARDS} of {len(df.columns)} columns.")
    st.html(
        style.column_cards(
            [
                {
                    "name": row["Column"],
                    "type": row["Type"],
                    "issues": issues_by_column.get(row["Column"], 0),
                    "complete": 1 - row["Missing %"] / 100,
                    "unique": int(row["Unique"]),
                    "bars": charts.mini_distribution(df[row["Column"]]),
                    "numeric": row["Column"] in numeric,
                }
                for _, row in analysis.columns.head(MAX_COLUMN_CARDS).iterrows()
            ]
        )
    )
# ------------------------------------------------------------------ explore

with tab_explore:
    tab_outliers, tab_anomalies, tab_correlation, tab_statistics, tab_data = st.tabs(
        [
            ":material/scatter_plot: Outliers",
            ":material/radar: Anomalies",
            ":material/hub: Correlation",
            ":material/functions: Statistics",
            ":material/table_rows: Data",
        ],
        key="explore_view",
    )

    with tab_outliers:
        st.html(style.intro(
            "scatter_plot", "#f0629a", "Outliers",
            f"A value is flagged when it lies below Q1 - {iqr_k:g} x IQR or above Q3 + {iqr_k:g} x IQR for its "
            "column. Flagged values are unusual, not necessarily wrong.",
        ))
        if not numeric:
            st.info("This dataset has no numeric columns to check.", icon=":material/info:")
        else:
            flagged_columns = outliers.summary[outliers.summary["Outliers"] > 0].sort_values(
                "Outliers", ascending=False, kind="stable"
            )
            flagged_values = int(outliers.summary["Outliers"].sum())
            st.html(style.stat_tiles([
                ("scatter_plot", "#f0629a", "Outlier records", f"{outliers.row_count:,}",
                 f"{outliers.row_count / max(overview['rows'], 1):.1%} of all records"),
                ("data_usage", "#f5a524", "Flagged values", f"{flagged_values:,}", "across all columns"),
                ("view_column", "#4f8cff", "Columns affected", f"{len(flagged_columns)} of {len(numeric)}",
                 "numeric columns"),
                ("tune", "#14b8a6", "Sensitivity", f"{iqr_k:g} x IQR", "set in the sidebar"),
            ]))

            list_column, chart_column = st.columns([2, 3], gap="medium")
            with list_column.container(border=True, key="panel_outlier_list", height="stretch"):
                st.html(style.panel_title("Outliers by column", "With the expected range for each column."))
                if flagged_columns.empty:
                    st.success("No outliers found with the current sensitivity.", icon=":material/check_circle:")
                else:
                    most = int(flagged_columns["Outliers"].max())
                    st.html(style.ranked_rows([
                        (
                            row["Column"],
                            f"{int(row['Outliers']):,}",
                            row["Outliers"] / most,
                            f"Expected {row['Lower bound']:,.6g} to {row['Upper bound']:,.6g} · "
                            f"{row['Outlier %']:g}% of records",
                            "#f0629a",
                        )
                        for _, row in flagged_columns.iterrows()
                    ]))
            with chart_column.container(border=True, key="panel_outlier_chart", height="stretch"):
                by_count = outliers.summary.sort_values("Outliers", ascending=False, kind="stable")["Column"].tolist()
                chosen = select("Distribution of", by_count, key="outlier_column")
                bounds = outliers.summary.set_index("Column").loc[chosen]
                show_chart(
                    charts.distribution_with_bounds(df[chosen], bounds["Lower bound"], bounds["Upper bound"]),
                    alt=f"Distribution of {chosen} with values outside the expected range highlighted",
                )
                if bounds["Note"]:
                    st.caption(f"{bounds['Note']}.")

            with st.expander("IQR details for every numeric column", icon=":material/table_chart:"):
                show_table(outliers.summary.round(3), alt="IQR bounds and outlier counts by column")
            if outliers.row_count:
                with st.container(border=True, key="panel_outlier_rows"):
                    st.html(style.panel_title(
                        "Records with outliers", "The first column names where each record is unusual."
                    ))
                    flagged_mask = outliers.mask[outliers.row_mask]
                    flagged = df.loc[flagged_mask.index].copy()
                    flagged.insert(
                        0,
                        "Outlier in",
                        flagged_mask.apply(lambda row: ", ".join(row.index[row.to_numpy(dtype=bool)]), axis=1),
                    )
                    show_rows(flagged, "records with outliers")

    with tab_anomalies:
        st.html(style.intro(
            "radar", "#7c5cff", "Anomalies",
            "Isolation Forest, an unsupervised machine-learning model, looks at numeric columns together and "
            "flags records whose combination of values is unusual, even when each value looks normal alone.",
        ))
        if not numeric:
            st.info("This dataset has no numeric columns, so anomaly detection cannot run.", icon=":material/info:")
        else:
            st.multiselect(
                "Columns used by the model",
                numeric,
                key="anomaly_columns",
                help="Identifier-like columns, such as row IDs, are left out by default because they carry no pattern.",
            )
            if not anomalies.ok:
                st.info(anomalies.message, icon=":material/info:")
            else:
                st.html(style.stat_tiles([
                    ("radar", "#7c5cff", "Flagged records", f"{anomalies.count:,}",
                     f"of {overview['rows']:,} records"),
                    ("percent", "#4f8cff", "Expected share", f"{contamination_pct}%", "set in the sidebar"),
                    ("view_column", "#14b8a6", "Columns used", f"{len(anomalies.columns)}", "numeric columns"),
                    ("trending_up", "#f0629a", "Highest score", f"{anomalies.scores.max():.3f}",
                     "higher means more unusual"),
                ]))
                drivers = pd.Series(dtype=object)
                if anomalies.count:
                    anomaly_key = f"{dataset_key}|{contamination}|{anomalies.columns}"
                    drivers = cached_explanations(df, anomaly_key, anomalies)
                flagged_scores = anomalies.scores[anomalies.mask].sort_values(ascending=False, kind="stable")

                chart_column, list_column = st.columns([3, 2], gap="medium")
                with chart_column.container(border=True, key="panel_anomaly_chart", height="stretch"):
                    plot_data = df[anomalies.columns].assign(**{SCORE_LABEL: anomalies.scores})
                    axis_options = [*anomalies.columns, SCORE_LABEL]
                    x_column, y_column = st.columns(2)
                    with x_column:
                        x_axis = select("Horizontal axis", axis_options, key="anomaly_x", index=0)
                    with y_column:
                        y_axis = select("Vertical axis", axis_options, key="anomaly_y", index=1)
                    show_chart(
                        charts.anomaly_scatter(plot_data, x_axis, y_axis, anomalies.mask),
                        alt=f"{y_axis} against {x_axis}, with flagged records highlighted",
                    )
                with list_column.container(border=True, key="panel_anomaly_list", height="stretch"):
                    st.html(style.panel_title("Most unusual records", "With the values that drive each score."))
                    if flagged_scores.empty:
                        st.success("No records were flagged.", icon=":material/check_circle:")
                    else:
                        top_score = float(flagged_scores.iloc[0])
                        st.html(style.ranked_rows([
                            (f"Record {label}", f"{score:.3f}", score / top_score, drivers.get(label, ""), "#7c5cff")
                            for label, score in flagged_scores.head(5).items()
                        ]))

                if anomalies.count:
                    with st.container(border=True, key="panel_anomaly_rows"):
                        st.html(style.panel_title(
                            "All flagged records",
                            "Most unusual first. Missing values are filled with the column median for scoring only.",
                        ))
                        flagged = df.loc[flagged_scores.index].copy()
                        flagged.insert(0, "Main drivers", drivers.reindex(flagged.index))
                        flagged.insert(0, SCORE_LABEL, flagged_scores.round(3))
                        show_rows(flagged, "flagged records")

    with tab_correlation:
        st.html(style.intro(
            "hub", "#14b8a6", "Correlation",
            "Pearson correlation: +1 means two columns rise together, -1 means one falls as the other rises, "
            "0 means no linear relationship.",
        ))
        corr = charts.correlation_matrix(df, numeric)
        if corr.empty:
            st.info("Correlation needs at least two numeric columns that vary.", icon=":material/info:")
        else:
            pairs = pd.DataFrame(
                [
                    {"Column A": first, "Column B": second, "Correlation": corr.loc[first, second]}
                    for position, first in enumerate(corr.columns)
                    for second in corr.columns[position + 1:]
                    if pd.notna(corr.loc[first, second])
                ],
                columns=["Column A", "Column B", "Correlation"],
            ).sort_values("Correlation", key=abs, ascending=False, kind="stable")
            strong = int((pairs["Correlation"].abs() >= 0.5).sum())
            best = pairs.iloc[0] if len(pairs) else None
            st.html(style.stat_tiles([
                ("view_column", "#4f8cff", "Columns compared", f"{len(corr)}",
                 f"first {charts.MAX_CORRELATION_COLUMNS} shown" if len(numeric) > charts.MAX_CORRELATION_COLUMNS
                 else "numeric columns"),
                ("link", "#14b8a6", "Strongest link", f"{best['Correlation']:+.2f}" if best is not None else "-",
                 f"{best['Column A']} and {best['Column B']}" if best is not None else "no pairs"),
                ("hub", "#7c5cff", "Strong relationships", f"{strong}", "pairs at 0.5 or beyond"),
            ]))

            map_column, list_column = st.columns([3, 2], gap="medium")
            with map_column.container(border=True, key="panel_correlation_map", height="stretch"):
                st.html(style.panel_title("Correlation map", "Teal is positive, pink is negative."))
                show_chart(charts.correlation_heatmap(corr, dark=is_dark_theme()),
                           alt="Correlation between each pair of numeric columns")
            with list_column.container(border=True, key="panel_correlation_list", height="stretch"):
                st.html(style.panel_title("Strongest relationships", "Bar length shows strength."))
                st.html(style.ranked_rows([
                    (
                        f"{row['Column A']} and {row['Column B']}",
                        f"{row['Correlation']:+.2f}",
                        abs(row["Correlation"]),
                        "Little or no relationship" if abs(row["Correlation"]) < 0.2
                        else "Rise together" if row["Correlation"] > 0 else "Move in opposite directions",
                        "#14b8a6" if row["Correlation"] >= 0 else "#f0629a",
                    )
                    for _, row in pairs.head(6).iterrows()
                ]))
            with st.expander("All pairs", icon=":material/table_chart:"):
                show_table(pairs.round(3), alt="Correlation for every pair of numeric columns")

    with tab_statistics:
        st.html(style.intro(
            "functions", "#4f8cff", "Statistics",
            "Summary figures for every column, and where values are missing.",
        ))
        if not analysis.numeric.empty:
            with st.container(border=True, key="panel_numeric_stats"):
                st.html(style.panel_title("Numeric columns"))
                show_table(analysis.numeric.round(3), alt="Summary statistics for numeric columns")
        if not analysis.text.empty:
            with st.container(border=True, key="panel_text_stats"):
                st.html(style.panel_title("Text columns", "The most common value in each column."))
                show_table(analysis.text, alt="Most common value in each text column")
        with st.container(border=True, key="panel_missing"):
            with_missing = analysis.missing[analysis.missing["Missing"] > 0]
            st.html(style.panel_title("Missing values", "Columns with at least one missing value."))
            if with_missing.empty:
                st.success("No missing values found.", icon=":material/check_circle:")
            else:
                st.html(style.ranked_rows([
                    (row["Column"], f"{int(row['Missing']):,}", row["Missing %"] / 100,
                     f"{row['Missing %']:g}% of records", "#7c5cff")
                    for _, row in with_missing.iterrows()
                ]))

    with tab_data:
        st.html(style.intro(
            "table_rows", "#f5a524", "Data",
            "The records exactly as they were loaded, before any fix.",
        ))
        with st.container(border=True, key="panel_preview"):
            st.html(style.panel_title("Preview", f"The first {min(100, len(df)):,} of {len(df):,} records."))
            show_table(df.head(100), alt="First 100 records of the dataset", hide_index=False)
        if not analysis.duplicates.empty:
            with st.container(border=True, key="panel_duplicates"):
                st.html(style.panel_title("Duplicate records", "Identical records are listed next to each other."))
                show_rows(analysis.duplicates, "duplicate records")

# ------------------------------------------------------------------ export

with tab_export:
    if cleaned is None or after is None:
        st.info("No fixes are selected yet. Choose fixes on the Issues tab to build a cleaned file.",
                icon=":material/info:")
        st.button("Go to issues", icon=":material/arrow_back:", on_click=go_to, args=(VIEW_ISSUES,),
                  key="export_to_issues")
        st.download_button(
            "Download report (.html)",
            data=build_html_report(dataset_name, analysis, iqr_k, contamination),
            file_name=f"{stem}_health_report.html",
            mime="text/html",
            icon=":material/description:",
        )
    else:
        result, new = cleaned.df, after.overview
        st.html(style.section("Before and after"))
        for column, (label, value, delta, colour) in zip(
            st.columns(4, border=True),
            [
                ("Health score", f"{after.health.score}", after.health.score - health.score, "normal"),
                ("Records", f"{new['rows']:,}", new["rows"] - overview["rows"], "off"),
                ("Missing values", f"{new['missing_cells']:,}", new["missing_cells"] - overview["missing_cells"],
                 "inverse"),
                ("Duplicate records", f"{new['duplicate_rows']:,}",
                 new["duplicate_rows"] - overview["duplicate_rows"], "inverse"),
            ],
        ):
            column.metric(label, value, delta=signed(delta), delta_color=colour)
        st.caption("The small figure under each number is the change from the original file.")

        if result.empty:
            st.error("The selected fixes remove every record. Change the selections on the Issues tab.",
                     icon=":material/error:")
        else:
            done_column, change_column = st.columns(2, gap="medium")
            with done_column:
                st.markdown("**What was done**")
                st.html(style.step_list(cleaned.log))
            with change_column:
                st.markdown("**What changed**")
                changes = [f"{len(cleaned.removed_rows):,} records removed"]
                if cleaned.removed_columns:
                    changes.append(f"{len(cleaned.removed_columns)} columns dropped")
                changes.append(f"{int(cleaned.changed_cells['Cells changed'].sum()):,} cells changed")
                st.caption(" · ".join(changes))
                if not cleaned.changed_cells.empty:
                    show_table(cleaned.changed_cells, alt="Number of cells changed in each column")

            if after.issues:
                with st.expander(f"Issues remaining after these fixes ({len(after.issues)})"):
                    for issue in after.issues:
                        with st.container(horizontal=True, vertical_alignment="center"):
                            severity_badge(issue.severity)
                            st.markdown(md(issue.title))
            else:
                st.success("No issues remain after these fixes.", icon=":material/check_circle:")

            with st.expander("Preview the cleaned data"):
                show_table(result.head(50), alt="First 50 records of the cleaned data", hide_index=False)
            if not cleaned.removed_rows.empty:
                with st.expander(f"Records that will be removed ({len(cleaned.removed_rows):,})"):
                    show_rows(cleaned.removed_rows, "removed records")

            st.html(style.section("Download"))
            with st.container(horizontal=True):
                st.download_button(
                    "Cleaned data (.csv)",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name=f"{stem}_cleaned.csv",
                    mime="text/csv",
                    type="primary",
                    icon=":material/download:",
                    key="cta_download",
                )
                st.download_button(
                    "Cleaning script (.py)",
                    data=build_script(steps, dataset_name, loaded.delimiter, loaded.encoding, contamination,
                                      anomalies.columns),
                    file_name=f"{stem}_cleaning.py",
                    mime="text/x-python",
                    icon=":material/code:",
                )
                st.download_button(
                    "Report (.html)",
                    data=build_html_report(dataset_name, analysis, iqr_k, contamination, cleaned=after,
                                           cleaning_log=cleaned.log),
                    file_name=f"{stem}_health_report.html",
                    mime="text/html",
                    icon=":material/description:",
                )
            st.caption("The script repeats these fixes on the original file, so the cleaning can be reproduced.")
