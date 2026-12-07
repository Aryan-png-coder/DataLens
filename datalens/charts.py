"""Plotly charts used by the app."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Colours: one blue for ordinary data, orange for flagged records, and a
# blue-grey-red scale for correlation (negative / none / positive).
PRIMARY = "#00a888"
FLAGGED = "#e76624"
BOUND_LINE = "#8a8a8a"
GRID = "rgba(140,150,170,0.16)"
NEGATIVE = "#f0629a"
POSITIVE = "#14b8a6"

MAX_SCATTER_POINTS = 5000
MAX_CORRELATION_COLUMNS = 30


def _tidy(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), barcornerradius=5,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def missing_bar(missing: pd.DataFrame) -> go.Figure:
    """Horizontal bars: share of missing values per column (columns with any)."""
    data = missing[missing["Missing"] > 0].sort_values("Missing %", ascending=True)
    fig = px.bar(
        data,
        x="Missing %",
        y="Column",
        orientation="h",
        text="Missing",
        hover_data={"Missing": ":,", "Missing %": ":.2f"},
        color_discrete_sequence=[PRIMARY],
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(title="Missing values (% of rows)", rangemode="tozero")
    fig.update_yaxes(title=None, type="category")
    return _tidy(fig, height=max(220, 34 * len(data) + 90))


def outlier_bar(summary: pd.DataFrame) -> go.Figure:
    """Horizontal bars: number of IQR outliers per numeric column."""
    data = summary[summary["Outliers"] > 0].sort_values("Outliers", ascending=True)
    fig = px.bar(
        data,
        x="Outliers",
        y="Column",
        orientation="h",
        text="Outliers",
        hover_data={"Outliers": ":,", "Outlier %": ":.2f"},
        color_discrete_sequence=[PRIMARY],
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(title="Outlier values", rangemode="tozero")
    fig.update_yaxes(title=None, type="category")
    return _tidy(fig, height=max(220, 34 * len(data) + 90))


def distribution_with_bounds(series: pd.Series, lower: float | None, upper: float | None, bins: int = 40) -> go.Figure:
    """Histogram of one column: bars outside the expected range are highlighted and the range is shaded."""
    values = series.dropna().astype(float)
    counts, edges = np.histogram(values, bins=min(bins, max(values.nunique(), 1)))
    centres = (edges[:-1] + edges[1:]) / 2
    width = (edges[1] - edges[0]) * 0.9
    has_bounds = lower is not None and upper is not None and pd.notna(lower) and pd.notna(upper)
    outside = (centres < lower) | (centres > upper) if has_bounds else np.zeros(len(centres), dtype=bool)
    ranges = [f"{left:,.6g} to {right:,.6g}" for left, right in zip(edges[:-1], edges[1:])]

    fig = go.Figure()
    for name, keep, colour in (("Within the expected range", ~outside, PRIMARY), ("Outside the range", outside, FLAGGED)):
        shown = keep & (counts > 0)
        if shown.any():
            fig.add_bar(
                x=centres[shown], y=counts[shown], width=width, name=name, marker_color=colour,
                customdata=[label for label, show in zip(ranges, shown) if show],
                hovertemplate="%{customdata}<br>%{y:,} records<extra></extra>",
            )
    if has_bounds:
        fig.add_vrect(x0=lower, x1=upper, fillcolor=PRIMARY, opacity=0.07, line_width=0, layer="below")
        for bound in (lower, upper):
            fig.add_vline(x=bound, line_dash="dash", line_color=BOUND_LINE, line_width=1)
    fig.update_xaxes(title=str(series.name))
    fig.update_yaxes(title="Records")
    fig.update_layout(barmode="overlay", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=None))
    return _tidy(fig, height=360)

def correlation_matrix(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Pearson correlation between numeric columns that actually vary."""
    usable = [column for column in columns if df[column].nunique(dropna=True) > 1]
    usable = usable[:MAX_CORRELATION_COLUMNS]
    if len(usable) < 2:
        return pd.DataFrame()
    return df[usable].corr(method="pearson")


def correlation_heatmap(corr: pd.DataFrame, dark: bool = False) -> go.Figure:
    """Heatmap from -1 (pink) through a neutral midpoint to +1 (teal), with readable cell labels."""
    if dark:
        negative, midpoint, positive, ink = "#c73a74", "#1b2238", "#0d8f84", "#ffffff"
    else:
        negative, midpoint, positive, ink = NEGATIVE, "#eef1f6", POSITIVE, "#0f172a"
    fig = px.imshow(
        corr,
        zmin=-1,
        zmax=1,
        color_continuous_scale=[(0.0, negative), (0.5, midpoint), (1.0, positive)],
        text_auto=".2f" if len(corr) <= 12 else False,
        aspect="auto",
    )
    fig.update_traces(xgap=4, ygap=4, textfont=dict(color=ink, size=13),
                      hovertemplate="%{x} and %{y}<br>correlation %{z:.2f}<extra></extra>")
    fig.update_coloraxes(colorbar=dict(title="", thickness=12, len=0.8, tickvals=[-1, -0.5, 0, 0.5, 1]))
    fig.update_xaxes(title=None, type="category", tickangle=-35, showgrid=False)
    fig.update_yaxes(title=None, type="category", showgrid=False)
    fig = _tidy(fig, height=max(430, 44 * len(corr) + 150))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig

def anomaly_scatter(df: pd.DataFrame, x: str, y: str, mask: pd.Series) -> go.Figure:
    """Scatter of two columns with anomaly-flagged records highlighted."""
    data = pd.DataFrame({x: df[x], "Record": mask.map({True: "Anomaly", False: "Normal"})})
    if y != x:
        data[y] = df[y]
    data["Row"] = df.index
    data = data.dropna(subset=[x, y] if y != x else [x])

    normal = data[data["Record"] == "Normal"]
    if len(normal) > MAX_SCATTER_POINTS:  # keep the chart responsive on big files
        normal = normal.sample(MAX_SCATTER_POINTS, random_state=0)
    data = pd.concat([normal, data[data["Record"] == "Anomaly"]])

    fig = px.scatter(
        data,
        x=x,
        y=y,
        color="Record",
        symbol="Record",
        category_orders={"Record": ["Normal", "Anomaly"]},
        color_discrete_map={"Normal": PRIMARY, "Anomaly": FLAGGED},
        symbol_map={"Normal": "circle", "Anomaly": "diamond"},
        hover_data={"Row": True, "Record": False},
        opacity=0.8,
    )
    fig.update_traces(marker=dict(size=8, line=dict(width=1, color="rgba(255,255,255,0.6)")))
    fig.update_layout(legend_title_text=None, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return _tidy(fig, height=440)

def mini_distribution(series: pd.Series, bins: int = 16, top: int = 8) -> list[int]:
    """Counts for a sparkline: histogram bins for numbers and dates, top categories otherwise."""
    values = series.dropna()
    if values.empty:
        return []
    if pd.api.types.is_bool_dtype(values):
        return [int(count) for count in values.value_counts().head(top)]
    if pd.api.types.is_numeric_dtype(values) or pd.api.types.is_datetime64_any_dtype(values):
        if values.nunique() == 1:
            return [len(values)]
        numbers = values.astype("int64") if pd.api.types.is_datetime64_any_dtype(values) else values.astype(float)
        return [int(count) for count in pd.cut(numbers, bins=bins).value_counts(sort=False)]
    return [int(count) for count in values.astype(str).value_counts().head(top)]
