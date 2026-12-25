# Customer churn prediction

Predict which telecom customers are likely to leave, and run the model through a full MLOps lifecycle on one machine: train, track, register, serve and detect drift.

**[Watch the demo](docs/demo.mp4)** to see the full loop: train, register, serve, predict and detect drift.

**[Read the case study](docs/case-study.md)** for the decisions, trade-offs and what I learned.

**Stack:** scikit-learn, MLflow, PostgreSQL, FastAPI, Evidently, Docker Compose, uv and Make.

[Overview](#overview) · [Architecture](#architecture) · [Setup](#setup) · [Lifecycle](#the-model-lifecycle) · [Screenshots](#screenshots) · [Production](#what-id-add-for-production)

## Overview

**The problem.** Can a telecom provider use nine months of customer activity to identify customers likely to leave by the end of month 12? The three-month gap gives the retention team time to act.

**The dataset.** [Iranian Churn](https://doi.org/10.24432/C5JW3Z) from the UCI Machine Learning Repository has 3,150 customers, and 15.7% of them left. The model uses 12 inputs, including call time, texts, complaints and account status. The target, `Churn`, is `1` if the customer left and `0` if they stayed. The CSV is included in this repository.

**The result.** The production model is a random forest with 200 trees. On customers held out from training, it scores:

| F1 | Precision | Recall | Accuracy |
| --- | --- | --- | --- |
| 0.818 | 0.833 | 0.803 | 0.949 |

**These scores are too optimistic for new customers.** Many rows look like slightly changed copies of the same customers, so the test data is very similar to the training data. When each customer's copies are kept together, average cross-validation F1 drops from 0.85 to about 0.41. The [case study](docs/case-study.md#the-result) explains how I checked.

F1 for the churn class is the main measure. Accuracy can mislead here, because predicting that nobody leaves would already be about 86% accurate on these customers. Precision shows how many flagged customers really left, and recall shows how many of the customers who left were flagged.

## Architecture

![Architecture diagram: train, track, register, serve and detect drift, with MLflow, PostgreSQL and FastAPI running in Docker Compose](docs/architecture.drawio.png)

The same flow as a Mermaid diagram:

```mermaid
flowchart LR
    data[(Customer data)] --> train[Train<br/>scikit-learn]
    train --> track[Track<br/>MLflow runs]
    track --> register[Register<br/>MLflow registry]
    register -->|production alias| serve[Serve<br/>FastAPI]
    serve -.->|not built yet:<br/>logged requests| drift[Detect drift<br/>Evidently]
    data -->|training reference| drift
    simulated[(Simulated<br/>shifted data)] --> drift
    drift -->|report and metrics| track
```

| Part | Where it runs | Job |
| --- | --- | --- |
| Training, registration and drift checks | Host, with `uv` | Run on demand through Make |
| MLflow, port 5002 | Docker Compose | Track runs, store model files and hold the registry |
| PostgreSQL | Docker Compose | Store MLflow's run and registry data |
| FastAPI, port 3000 | Docker Compose | Load the production model and return predictions |

## Setup

You need Git, Docker with Compose, [`uv`](https://docs.astral.sh/uv/getting-started/installation/), GNU Make and `curl`. Ports 3000 and 5002 must be free.

### First launch

```bash
git clone https://github.com/smir22/customer-churn.git
cd customer-churn
make bootstrap
```

This runs four steps in order. You can also run each one separately.

| Command | What happens |
| --- | --- |
| `make setup` | Install locked dependencies, create `.env` if missing and wait for PostgreSQL and MLflow to become healthy. |
| `make train` | Train a classifier and log the run to [MLflow](http://localhost:5002). |
| `make register` | Register the best run and set the production alias if it beats the current model or no model is deployed. |
| `make serve` | Build the API and wait for a successful prediction from `customer-churn-predictor@production`. |

If you already have a `.env` file, make sure it defines `POSTGRES_PASSWORD`. Setup preserves the existing file. A healthy MLflow server can have an empty registry, which is why registration comes before serving.

The first launch trains the default 100-tree model, which scores a test F1 of 0.809. To get the 200-tree model described above, follow [the lifecycle commands](#the-model-lifecycle).

Ask for a prediction. The response is `{"prediction":0}`, meaning this customer is expected to stay.

```bash
curl -fsS http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"call_failure": 8, "complains": 0, "subscription_length": 38, "charge_amount": 0, "seconds_of_use": 4370, "frequency_of_use": 71, "frequency_of_sms": 5, "distinct_called_numbers": 17, "tariff_plan": 1, "status": 1, "age": 30, "customer_value": 197.64}}'
```

You can also try it in [Swagger UI](http://localhost:3000/docs). Then run `make drift-check` to complete the loop.

### Everyday commands

Use `make up` to start an existing stack without retraining. Run `make help` to list all commands.

```bash
make up
make status
curl -fsS http://localhost:3000/ready
```

Make uses `http://localhost:5002` for host commands, even if your shell points to another MLflow server. You can override `MLFLOW_TRACKING_URI` on the Make command line. For example, `make drift-check MLFLOW_TRACKING_URI=` saves the reports locally and skips MLflow.

### Running without Make

<details>
<summary>Expand the first-launch commands</summary>

**1. Start PostgreSQL and MLflow.**

```bash
uv sync --locked
if [ ! -f .env ]; then
  (umask 077 && uv run --locked python -c 'import secrets; print("POSTGRES_PASSWORD=" + secrets.token_hex(24))' > .env)
fi
docker compose up -d --build --wait postgres mlflow
```

**2. Train and register the first model.** Set the tracking URI again in any new terminal where you run training, registration or monitoring.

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

</details>

### Service health and shutdown

Compose waits for PostgreSQL to accept connections before starting MLflow, then waits for MLflow's `/health` endpoint before starting the API. The API's `/ready` check runs a prediction. All three services should show `healthy`.

- Docker restarts containers that exit unexpectedly. A failed health check alone does not trigger a restart.
- If the API keeps restarting, run `docker compose logs --tail=50 serving`. If the production alias is missing, run `make register` and `make serve`. Train first if there are no runs.
- Use `make down` to stop the stack. Keep the PostgreSQL volume and `mlflow-artifacts/` so the registry and model files survive. Removing the volume with `docker compose down -v` deletes the registry.

## The model lifecycle

1. **Train.** `make train` holds out 30% of customer profiles for testing, then runs five-fold cross-validation on the rest. Customers with identical inputs always stay on the same side of a split, so the model isn't tested on a profile it has already seen.
2. **Track.** Each run logs its settings, scores, dataset hash, package versions and model to MLflow.
3. **Register.** `make register` finds the run with the highest mean cross-validation F1. It moves the `production` alias only if that run beats the current model and passes a sample prediction. Test scores are never used to choose a model.
4. **Serve.** The API loads whichever version holds the `production` alias. It only knows the model's name and alias, never a file path, so a new model can go live without changing or rebuilding the API. `make reload` switches to a newly promoted model without a restart. If the new model fails to load or predict, the API keeps the old one.
5. **Detect drift.** `make drift-check` compares the training data with current data, saves `drift_report.html` and `drift_summary.json`, and logs both to MLflow.

To take another model through the loop:

```bash
make train TRAIN_ARGS="--n-estimators 200"
make register
make reload
```

### Drift results

The current data is simulated: call time is tripled and texts are cut to about a quarter. Evidently flags exactly those two features out of 12. It measures how far each feature's distribution moved and flags scores of 0.1 or more. Call time scored 2.15, texts 0.49 and the other ten 0.

In a separate check on the held-out customers, the same shift cut the production model's F1 from 0.82 to 0.68.

The check reports dataset drift when at least 10% of features change. That suits the 2,187 rows compared here, but small batches give false alarms. In a test with unshifted data, 19 of 40 samples of 200 rows were flagged, compared with 1 of 40 samples of 500 rows.

The first check creates both CSVs. Later checks reuse them, and `make generate-drift` replaces them.

## Screenshots

**MLflow runs.** Four forests compared. The 200-tree run has the highest mean cross-validation F1 (`cv_f1_mean`), so it was promoted.

![Four MLflow runs compared by parameters and metrics](docs/screenshots/mlflow-comparison.png)

**Registered model.** Version 1 holds the `production` alias that the API loads.

![Registered churn model with the production alias on version 1](docs/screenshots/mlflow-registry.png)

**Prediction response.** The API predicts that this customer will stay.

![Swagger UI showing a 200 response with prediction 0](docs/screenshots/prediction.png)

**Drift report.** Evidently detects the simulated change in 2 of 12 features.

![Evidently report showing dataset drift detected in 2 of 12 columns](docs/screenshots/drift-report.png)

**Drift run in MLflow.** Each check is logged with its result, threshold and dataset hashes.

![MLflow monitoring run with drift metrics and dataset hashes](docs/screenshots/mlflow-monitoring.png)

## What I'd add for production

This project runs on one machine and has no automated tests yet. These are the changes I'd make, starting with the most important.

| Area | Now | Production |
| --- | --- | --- |
| Tests and CI | Manual checks | Test the data split, promotion rule and API in GitHub Actions, then build and scan the images |
| Security | Local ports only, with no login on the API or MLflow | TLS, authentication, restricted access to `/reload` and a secrets manager |
| Storage | Local PostgreSQL volume and model folder | Managed PostgreSQL and object storage, such as Amazon RDS and S3, with backups |
| Deployment | Docker Compose on one machine | Kubernetes with several API replicas, defined in Terraform |
| Model releases | One alias switches all traffic | A canary release with automatic rollback |
| Monitoring | Drift checks on simulated data, run by hand | Log real requests, schedule drift checks and track latency and errors in Prometheus and Grafana |
| Retraining | Run by hand | Trigger retraining from drift or a drop in F1 once real outcomes arrive, with approval before promotion |

## Dataset credit

[Iranian Churn](https://doi.org/10.24432/C5JW3Z) (2020), UCI Machine Learning Repository. Licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
