# Customer churn prediction

Can a telecom provider use nine months of customer activity to identify customers likely to leave by the end of month 12? The three-month gap gives the retention team time to act.

This project trains and compares churn classifiers, serves the production model through FastAPI and checks for changes in customer behaviour with Evidently.

## Getting started

Run the commands below from the repository root with Docker Compose and `uv` installed. The repository includes `data/CustomerChurn.csv`. Each row represents one customer, and the target `Churn` is `1` if they left and `0` if they stayed. Run `uv run python -m src.explore` to inspect the data.

### First launch

**1. Start PostgreSQL and MLflow.** Create a local database password once. If you already have a `.env` file, keep its existing `POSTGRES_PASSWORD` value.

```bash
uv sync --locked
if [ ! -f .env ]; then
  (umask 077 && uv run --locked python -c 'import secrets; print("POSTGRES_PASSWORD=" + secrets.token_hex(24))' > .env)
fi
docker compose up -d --build --wait postgres mlflow
```

**2. Train and register the first model.** A healthy [MLflow server](http://localhost:5002) can have an empty registry. The API loads `customer-churn-predictor@production` at startup, so create the alias before starting the API. Set the tracking URI again in any new terminal where you run training, registration or monitoring.

```bash
export MLFLOW_TRACKING_URI=http://localhost:5002
uv run --locked python -m src.train_pipeline
uv run --locked python -m src.register
```

**3. Start the API and verify readiness.**

```bash
docker compose up -d --build --wait serving
curl -fsS http://localhost:3000/ready
```

Expect `{"status":"ready"}` after the model makes a sample prediction. Try `POST /predict` with the example in [Swagger UI](http://localhost:3000/docs).

### Subsequent launches

```bash
docker compose up -d --wait
docker compose ps
```

Compose waits for PostgreSQL to accept connections before starting MLflow, then waits for MLflow's `/health` endpoint before starting the API. The API's `/ready` check runs a prediction. All three services should show `healthy`.

- Docker restarts containers that exit unexpectedly. A failed health check alone does not trigger a restart.
- If the API keeps restarting, run `docker compose logs --tail=50 serving`. If the production alias is missing, repeat steps 2 and 3.
- Use `docker compose down` to stop the stack. Keep the PostgreSQL volume and `mlflow-artifacts/` so the registry and model files survive. Removing the volume with `down -v` deletes the registry.

## Evaluation plan

Start with a random forest classifier and use the F1 score for the churn class to compare runs. Track precision and recall separately to understand the trade-off between contacting customers who would have stayed and missing customers who leave.

## Workflow

```mermaid
flowchart LR
    A[Customer data] --> B[Train and evaluate]
    B --> C[Track runs in MLflow]
    C --> D[Register best model]
    D -->|production alias| E[FastAPI predictions]
    A -->|Training reference| F[Evidently drift report]
    G[Simulated current data] --> F
```

Docker Compose runs PostgreSQL, MLflow and the prediction API. Training and drift checks run locally with `uv`. The drift check compares training data with a deliberately shifted sample.

## Dataset credit

[Iranian Churn](https://doi.org/10.24432/C5JW3Z) (2020), UCI Machine Learning Repository. Licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
