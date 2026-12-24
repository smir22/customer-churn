import pandas as pd

from src.features import DATA_PATH, FEATURE_NAMES, TARGET, normalize_column


def main():
    df = pd.read_csv(DATA_PATH)
    df = df.rename(columns=normalize_column)

    row_count, column_count = df.shape
    missing_by_column = df.isna().sum()
    total_missing = missing_by_column.sum()
    duplicate_count = df.duplicated().sum()

    print(f"Rows: {row_count} | Columns: {column_count}")
    print(f"Missing values: {total_missing}")
    print(f"Duplicate rows beyond the first occurrence: {duplicate_count}")

    # Show one row per column so we can compare distributions and missing values.
    summary = df.describe().T
    summary.insert(0, "dtype", df.dtypes)
    summary.insert(1, "missing", missing_by_column)
    rounded_summary = summary.round(2)
    print(rounded_summary.to_string())

    # Sort by the churn label so customers who stayed appear first.
    counts = df[TARGET].value_counts()
    counts = counts.sort_index()
    percentages = 100 * counts / row_count
    churn_summary = pd.DataFrame({"customers": counts, "percent": percentages.round(2)})
    print("\nChurn (0 = stayed, 1 = left)")
    print(churn_summary)

    # Check whether account status reveals the churn outcome.
    churn_by_status = pd.crosstab(df["status"], df[TARGET])
    print("\nChurn by account status")
    print(churn_by_status)

    # Check whether age group adds information beyond age.
    ages_by_group = df.groupby("age_group")["age"].unique()
    print("\nAges recorded in each age group")
    print(ages_by_group)

    # Count profiles where customers with identical features had different outcomes.
    labels_per_profile = df.groupby(FEATURE_NAMES)[TARGET].nunique()
    has_both_outcomes = labels_per_profile > 1
    conflicting_profile_count = has_both_outcomes.sum()
    print(f"Distinct input profiles: {len(labels_per_profile)}")
    print(f"Profiles with both churn outcomes: {conflicting_profile_count}")


if __name__ == "__main__":
    main()
