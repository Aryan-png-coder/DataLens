# DataLens

**AI-powered CSV health checker.** Upload a CSV file and get a health score, a ranked list of data-quality
issues with one-click fixes, and a cleaned file to download.

## Run it

**Windows:** double-click `run_app.bat`. The first run sets everything up; after that it opens straight away.

**From a terminal:**

```bash
python -m venv .venv
source .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. No file handy? Click **Try the sample dataset**.

## How it works

1. **Overview** shows the health score (0 to 100), its four parts and the most serious issues.
2. **Issues** lists every problem, most serious first. Choose a fix on each card and watch the projected score
   update. **Select recommended fixes** applies the safe repairs in one click.
3. **Columns** shows one card per column: type, completeness and the shape of its values.
4. **Explore** holds the detail: outlier distributions, explained anomalies, correlations and statistics.
5. **Export** compares before and after, then offers the cleaned CSV, a Python script that reproduces the
   cleaning, and a shareable HTML report.

The uploaded file is never modified, and nothing is changed unless you choose a fix.

## What it checks

| Check | Method |
| --- | --- |
| Missing values | Count and share per column; empty columns. |
| Duplicate records | Rows that repeat an earlier row exactly. |
| Numbers stored as text | Text columns where at least 80% of values are numbers. |
| Dates stored as text | Text columns where at least 90% of values read as dates. |
| Extra spaces and spelling variants | Values that differ only by spacing or letter case. |
| Invalid emails and phone numbers | Format check on email and phone columns. |
| Outliers | IQR method: values below `Q1 - k x IQR` or above `Q3 + k x IQR` (k = 1.5 by default). |
| Anomalies | Isolation Forest on numeric columns, with the columns that drive each flagged record. |
| Constant columns | Columns with the same value in every record. |

## The health score

The score is the percentage of records that pass all four checks below, rounded down.

| Part | A record passes when |
| --- | --- |
| Completeness | it has no missing values |
| Uniqueness | it does not repeat an earlier record |
| Consistency | it has no type, spelling or spacing problem |
| Validity | it has no outlier or invalid format |

Grades: A from 95, B from 85, C from 70, D from 50, E below 50. Anomalies are listed for review but do not
affect the score, because the number flagged follows the "expected anomalies" setting.

## Project layout

```
app.py                 Streamlit interface
datalens/
  loader.py            CSV reading (encoding, separator, friendly errors)
  profiling.py         Dimensions, data types, statistics
  quality.py           Missing values, duplicates, IQR outliers
  checks.py            Spacing, spelling, date, email and phone checks
  anomaly.py           Isolation Forest and anomaly explanations
  issues.py            Ranked issues, fix options, health score
  recipe.py            Cleaning steps and the exported Python script
  analysis.py          Runs every check on a dataset
  charts.py            Plotly charts
  report.py            Downloadable HTML report
sample_data/           Sample dataset and the script that generates it
tests/                 Automated tests
.streamlit/config.toml Theme and server settings
```

## Tests

```bash
python -m pytest tests
```

## Technology

Python, Pandas, NumPy, scikit-learn, Plotly, Streamlit.
