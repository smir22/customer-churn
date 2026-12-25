from src.data import load_data, prepare_training_data, split_data
from src.features import DATA_PATH, DRIFTED_PATH, FEATURE_NAMES, REFERENCE_PATH, TARGET


def main() -> None:
    raw_data = load_data(DATA_PATH)
    data = prepare_training_data(raw_data)

    # Use the same training rows as the model and keep the test set out of the reference.
    X = data[FEATURE_NAMES]
    y = data[TARGET]
    reference, _, _, _ = split_data(X, y)
    reference.to_csv(REFERENCE_PATH, index=False)

    # Simulate longer calls and fewer texts. SMS counts must stay whole numbers.
    # Leave customer_value unchanged so only two known features drift.
    # In real data it would change too, because it depends on calls and texts.
    drifted = reference.copy()
    drifted["seconds_of_use"] = reference["seconds_of_use"] * 3
    drifted["frequency_of_sms"] = reference["frequency_of_sms"] // 4
    drifted.to_csv(DRIFTED_PATH, index=False)

    print(f"Saved {len(reference)} rows each to {REFERENCE_PATH.name} and {DRIFTED_PATH.name}")


if __name__ == "__main__":
    main()
