import pandas as pd

from src.features import DATA_PATH, FEATURE_NAMES, TARGET, normalize_column


def main():
    df = pd.read_csv(DATA_PATH).rename(columns=normalize_column)
    print(f"Rows: {len(df)} | Columns: {len(df.columns)}")
    print(f"Missing values: {df.isna().sum().sum()}")
    print(f"Duplicate rows beyond the first occurrence: {df.duplicated().sum()}")

    summary = df.describe().T    # Generates statistics for df ie mean, std, min etc
    summary.insert(0, "dtype", df.dtypes)
    summary.insert(1, "missing", df.isna().sum())
    print(summary.round(2).to_string())
    # We print these to understand skew and distribution

    # Calculate Churn %
    counts = df[TARGET].value_counts().sort_index()
    print("\nChurn (0 = stayed, 1 = left)")
    print(pd.DataFrame({"customers": counts, "percent": (100 * counts / len(df)).round(2)}))

    # Investigating potential data leakage - is Status & Churn the same?
    print("\nChurn by account status")
    print(pd.crosstab(df["status"], df[TARGET]))

    # Investigating age vs age group, are they different or the same?
    print("\nAges recorded in each age group")
    print(df.groupby("age_group")["age"].unique())

    # Identifying if any features
    labels_per_profile = df.groupby(FEATURE_NAMES)[TARGET].nunique()
    print(f"Distinct input profiles: {len(labels_per_profile)}")
    print(f"Profiles with both churn outcomes: {(labels_per_profile > 1).sum()}")


if __name__ == "__main__":
    main()
