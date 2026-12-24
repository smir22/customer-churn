# Customer churn prediction

Can a telecom provider use nine months of customer activity to identify customers likely to leave by the end of month 12? The three-month gap gives the retention team time to act.

This project will build a local MLOps workflow for training, comparing and serving churn classifiers, then monitoring how customer behaviour changes over time.

## Getting started

The project is at the data exploration stage. The training script and services are still to come.

1. Download [Iranian Churn from the UCI Machine Learning Repository](https://doi.org/10.24432/C5JW3Z).
2. Extract `Customer Churn.csv` and save it as `data/CustomerChurn.csv`.
3. Run `uv run python -m src.explore` to inspect column names, data types, missing values, duplicate rows and class balance. Some column names contain repeated spaces.

Each row represents one customer. The target column, `Churn`, is `1` if the customer left and `0` if they stayed. Before training, check that each input would have been available at the end of month nine.

## Evaluation plan

Start with a random forest classifier and use the F1 score for the churn class to compare runs. Track precision and recall separately to understand the trade-off between contacting customers who would have stayed and missing customers who leave.

## Planned workflow

```mermaid
flowchart LR
    A[Customer data] --> B[Train and evaluate]
    B --> C[Track runs in MLflow]
    C --> D[Register best model]
    D -->|production alias| E[FastAPI predictions]
    A -->|Training reference| F[Evidently drift report]
    G[Simulated current data] --> F
```

Docker Compose will run PostgreSQL, MLflow and the prediction API. Training and drift checks will run locally with `uv`. The first drift check will compare training data with a deliberately shifted sample so the report can be checked against known changes.

## Dataset credit

[Iranian Churn](https://doi.org/10.24432/C5JW3Z) (2020), UCI Machine Learning Repository. Licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
