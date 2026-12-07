"""Self-contained HTML data-health report that can be downloaded and shared."""

from __future__ import annotations

from datetime import datetime
from html import escape

import pandas as pd

from .analysis import Analysis
from .issues import SCORED_DIMENSIONS, Health

GRADE_COLOURS = {"A": "#0a8f2a", "B": "#0a8f2a", "C": "#a86b00", "D": "#c2571f", "E": "#c22f30"}
SEVERITY_LABELS = {"high": "High", "medium": "Medium", "low": "Low"}

STYLE = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#0f172a;background:#f6f8fb;margin:0;padding:32px;line-height:1.5}
main{max-width:920px;margin:0 auto;background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:36px 40px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 10px}
.muted{color:#5b6779;font-size:13px}
.scores{display:flex;gap:20px;flex-wrap:wrap;margin-top:22px}
.score{flex:1;min-width:190px;border:1px solid #e2e8f0;border-radius:12px;padding:16px 18px}
.score .value{font-size:40px;font-weight:700;line-height:1.1}
.score .label{font-size:13px;color:#5b6779}
.bar{height:8px;border-radius:4px;background:#e8edf3;overflow:hidden;margin:4px 0 12px}
.bar span{display:block;height:100%;background:#0f766e;border-radius:4px}
.dimension{display:flex;justify-content:space-between;font-size:14px}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid #e8edf3;vertical-align:top}
th{font-weight:600;color:#3d4a5c;background:#f6f8fb}
td.number,th.number{text-align:right;font-variant-numeric:tabular-nums}
.tag{display:inline-block;padding:1px 9px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid}
.high{color:#b3261e;border-color:#f1b5b1;background:#fdf1f0}
.medium{color:#8a5300;border-color:#efd09a;background:#fdf6e8}
.low{color:#1d5fae;border-color:#b5d0f0;background:#f0f6fd}
ul{margin:6px 0;padding-left:20px}footer{margin-top:30px;font-size:12.5px;color:#5b6779}
@media print{body{background:#fff;padding:0}main{border:0}}
"""


def _table(df: pd.DataFrame, numeric: tuple[str, ...] = ()) -> str:
    head = "".join(f'<th class="{"number" if column in numeric else ""}">{escape(str(column))}</th>' for column in df.columns)
    body = []
    for row in df.itertuples(index=False):
        cells = []
        for column, value in zip(df.columns, row):
            if isinstance(value, float):
                text = "" if pd.isna(value) else f"{value:,.4g}"
            elif isinstance(value, int) and not isinstance(value, bool):
                text = f"{value:,}"
            else:
                text = "" if value is None else str(value)
            cells.append(f'<td class="{"number" if column in numeric else ""}">{escape(text)}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _score_card(title: str, health: Health) -> str:
    colour = GRADE_COLOURS[health.grade]
    return (
        f'<div class="score"><div class="label">{escape(title)}</div>'
        f'<div class="value" style="color:{colour}">{health.score}<span style="font-size:18px;color:#5b6779"> / 100</span></div>'
        f'<div class="label">Grade {health.grade} · {health.label} · {health.clean_rows:,} of {health.rows:,} records clean</div></div>'
    )


def build_html_report(
    dataset_name: str,
    analysis: Analysis,
    iqr_k: float,
    contamination: float,
    cleaned: Analysis | None = None,
    cleaning_log: list[str] | None = None,
) -> str:
    """Assemble the report. ``cleaned`` and ``cleaning_log`` add an "after cleaning" section."""
    overview, health = analysis.overview, analysis.health
    parts = [
        "<!DOCTYPE html>",
        f'<html lang="en"><head><meta charset="utf-8"><title>Data health report: {escape(dataset_name)}</title>',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<style>{STYLE}</style></head><body><main>",
        "<h1>Data health report</h1>",
        f'<div class="muted">{escape(dataset_name)} · generated {datetime.now():%d %B %Y, %H:%M} by DataLens</div>',
        '<div class="scores">',
        _score_card("Health score", health),
    ]
    if cleaned is not None:
        parts.append(_score_card("After the selected fixes", cleaned.health))
    parts.append("</div>")

    parts.append("<h2>Score breakdown</h2>")
    for dimension in SCORED_DIMENSIONS:
        value = health.dimensions[dimension]
        parts.append(
            f'<div class="dimension"><span>{dimension.capitalize()}</span>'
            f"<span>{value:.1f}% · {health.affected[dimension]:,} records affected</span></div>"
            f'<div class="bar"><span style="width:{value:.1f}%"></span></div>'
        )
    parts.append('<div class="muted">The health score is the share of records that pass all four checks.</div>')

    summary = pd.DataFrame(
        [
            ("Total records", f"{overview['rows']:,}"),
            ("Columns", f"{overview['columns']:,}"),
            ("Missing values", f"{overview['missing_cells']:,} ({overview['missing_pct']:.2f}% of cells)"),
            ("Duplicate records", f"{overview['duplicate_rows']:,}"),
            (f"Outlier records (IQR × {iqr_k:g})", f"{analysis.outliers.row_count:,}"),
        ],
        columns=["Metric", "Result"],
    )
    anomalies = analysis.anomalies
    if anomalies is not None:
        result = f"{anomalies.count:,}" if anomalies.ok else f"Not run: {anomalies.message}"
        summary.loc[len(summary)] = (f"Anomalies (Isolation Forest, {contamination:.0%} expected)", result)
    parts += ["<h2>Summary</h2>", _table(summary)]

    parts.append(f"<h2>Issues found ({len(analysis.issues)})</h2>")
    if analysis.issues:
        rows = "".join(
            f'<tr><td><span class="tag {issue.severity}">{SEVERITY_LABELS[issue.severity]}</span></td>'
            f"<td><strong>{escape(issue.title)}</strong><br><span class=\"muted\">{escape(issue.detail)}</span></td>"
            f'<td class="number">{issue.count:,}</td></tr>'
            for issue in analysis.issues
        )
        parts.append(
            '<table><thead><tr><th>Severity</th><th>Issue</th><th class="number">Records</th></tr></thead>'
            f"<tbody>{rows}</tbody></table>"
        )
    else:
        parts.append("<p>No issues were found.</p>")

    if cleaning_log:
        parts.append("<h2>Fixes applied</h2><ul>")
        parts += [f"<li>{escape(line)}</li>" for line in cleaning_log]
        parts.append("</ul>")

    parts += ["<h2>Columns</h2>", _table(analysis.columns, numeric=("Non-null", "Missing", "Missing %", "Unique"))]
    parts.append(
        "<footer>Outliers and anomalies are flagged for review. An unusual value is not necessarily a wrong one."
        "</footer></main></body></html>"
    )
    return "\n".join(parts)
