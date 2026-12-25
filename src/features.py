from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "CustomerChurn.csv"
REFERENCE_PATH = DATA_PATH.with_name("reference.csv")
DRIFTED_PATH = DATA_PATH.with_name("drifted.csv")
TARGET = "churn"

# Exclude age_group because each age already maps to one group in this dataset.
# Exclude churn because it's the outcome we're predicting. Using it as an input would leak the answer.
# Use account status from the observation period, before the churn outcome.
FEATURE_NAMES = [
    "call_failure",
    "complains",
    "subscription_length",
    "charge_amount",
    "seconds_of_use",
    "frequency_of_use",
    "frequency_of_sms",
    "distinct_called_numbers",
    "tariff_plan",
    "status",
    "age",
    "customer_value",
]

# First customer in the CSV, using only the inputs expected at prediction time.
SAMPLE_ROW = {
    "call_failure": 8,
    "complains": 0,
    "subscription_length": 38,
    "charge_amount": 0,
    "seconds_of_use": 4370,
    "frequency_of_use": 71,
    "frequency_of_sms": 5,
    "distinct_called_numbers": 17,
    "tariff_plan": 1,
    "status": 1,
    "age": 30,
    "customer_value": 197.64,
}


def normalize_column(name: str) -> str:
    # split() collapses repeated spaces such as those in "Call  Failure".
    lowercase_name = name.lower()
    words = lowercase_name.split()
    normalized_name = "_".join(words)
    return normalized_name
