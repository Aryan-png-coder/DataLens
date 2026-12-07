"""Generate sample_messy.csv: a 1,000-record dataset with deliberate quality issues.

Run from the project folder:  python sample_data/generate_sample.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).with_name("sample_messy.csv")


def build_sample(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 988  # 12 duplicate rows are appended below to reach 1,000

    age = rng.integers(21, 61, n)
    experience = np.clip(age - 21 - rng.integers(0, 6, n), 0, None)
    salary = (28000 + experience * 1900 + rng.normal(0, 6000, n)).round(-2)
    satisfaction = np.clip(rng.normal(7, 1.5, n), 1, 10).round(1)
    hours = np.clip(rng.normal(40, 4, n), 20, 60).round(1)

    df = pd.DataFrame(
        {
            "employee_id": np.arange(1001, 1001 + n),
            "age": age.astype(float),
            "department": rng.choice(["Sales", "Engineering", "Marketing", "Support", "Finance"], n),
            "city": rng.choice(["Pune", "Mumbai", "Delhi", "Bengaluru", "Hyderabad"], n),
            "years_experience": experience.astype(float),
            "monthly_hours": (hours * 4).round(0),
            "salary": salary,
            "satisfaction_score": satisfaction,
            "bonus_pct": rng.choice([5, 8, 10, 12, 15], n).astype(object),
        }
    )

    # Outliers: impossible or extreme single values.
    outlier_rows = rng.choice(n, 20, replace=False)
    df.loc[outlier_rows[:8], "salary"] = rng.integers(400000, 900000, 8).astype(float)
    df.loc[outlier_rows[8:14], "age"] = rng.choice([2, 5, 97, 110, 120, 135], 6).astype(float)
    df.loc[outlier_rows[14:], "monthly_hours"] = rng.choice([10, 15, 320, 350, 400, 420], 6).astype(float)

    # Anomalies: each value is plausible alone, the combination is not
    # (very young with long experience and top salary).
    anomaly_rows = rng.choice(np.setdiff1d(np.arange(n), outlier_rows), 10, replace=False)
    df.loc[anomaly_rows, "age"] = 22.0
    df.loc[anomaly_rows, "years_experience"] = 34.0
    df.loc[anomaly_rows, "salary"] = 98000.0
    df.loc[anomaly_rows, "satisfaction_score"] = 1.5

    # Inconsistent data type: a numeric column with a few text entries.
    bad_rows = rng.choice(n, 6, replace=False)
    df.loc[bad_rows, "bonus_pct"] = ["ten", "12%", "n.a.", "five", "8 percent", "tbd"]

    # Dates stored as text, with a few unreadable entries.
    joined = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 3650, n), unit="D")
    df["join_date"] = joined.strftime("%Y-%m-%d")
    df.loc[rng.choice(n, 5, replace=False), "join_date"] = "not recorded"

    # Email addresses, a few of them invalid.
    df["email"] = "user" + df["employee_id"].astype(str) + "@example.com"
    df.loc[rng.choice(n, 7, replace=False), "email"] = [
        "user.example.com", "no email", "user@", "@example.com", "user at example.com", "user@example", "none given",
    ]

    # Untidy text: extra spaces and inconsistent letter case.
    space_rows = rng.choice(n, 15, replace=False)
    df.loc[space_rows, "city"] = "  " + df.loc[space_rows, "city"] + " "
    case_rows = rng.choice(np.setdiff1d(np.arange(n), space_rows), 14, replace=False)
    df.loc[case_rows[:7], "city"] = df.loc[case_rows[:7], "city"].str.lower()
    df.loc[case_rows[7:], "city"] = df.loc[case_rows[7:], "city"].str.upper()

    # Missing values.
    for column, count in {"age": 12, "salary": 14, "satisfaction_score": 10, "city": 9}.items():
        df.loc[rng.choice(n, count, replace=False), column] = np.nan

    # Duplicate records.
    duplicates = df.sample(12, random_state=seed)
    df = pd.concat([df, duplicates], ignore_index=True)

    # Whole-number columns are written without a trailing ".0".
    for column in ["age", "years_experience", "monthly_hours"]:
        df[column] = df[column].round().astype("Int64")
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    sample = build_sample()
    sample.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(sample):,} rows to {OUTPUT}")
