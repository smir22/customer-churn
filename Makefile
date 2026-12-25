# Keep host commands on this project's MLflow server, even after using another lab.
export MLFLOW_TRACKING_URI := http://localhost:5002
API_URL := http://localhost:3000
PYTHON := uv run --locked python

.PHONY: help bootstrap setup train register serve up down status reload generate-drift drift-check

help:
	@echo "make bootstrap       First launch: set up, train, register and serve"
	@echo "make setup           Install dependencies and start PostgreSQL and MLflow"
	@echo "make train           Train a model (optional TRAIN_ARGS='--n-estimators 200')"
	@echo "make register        Promote the best run if its mean CV F1 improves"
	@echo "make serve           Build and start the prediction API"
	@echo "make up              Start the existing stack without retraining"
	@echo "make down            Stop the stack and keep the data"
	@echo "make status          Show service health"
	@echo "make reload          Load the current production alias into the running API"
	@echo "make generate-drift  Recreate the reference and shifted CSVs"
	@echo "make drift-check     Compare the datasets and log the report"

# Run in order. The API needs a registered model before it can start.
bootstrap: setup
	$(MAKE) train
	$(MAKE) register
	$(MAKE) serve

# This file target runs only when .env is missing.
.env:
	@umask 077 && $(PYTHON) -c 'import secrets; print("POSTGRES_PASSWORD=" + secrets.token_hex(24), file=open(".env", "x"))'

setup: .env
	uv sync --locked
	docker compose up -d --build --wait postgres mlflow

train:
	$(PYTHON) -m src.train_pipeline $(TRAIN_ARGS)

register:
	$(PYTHON) -m src.register

serve:
	docker compose up -d --build --wait serving

up:
	docker compose up -d --wait

down:
	docker compose down

status:
	docker compose ps

reload:
	curl -fsS -X POST "$(API_URL)/reload"
	@echo

generate-drift:
	$(PYTHON) -m src.generate_drift

# Generate the first pair automatically. Preserve existing inputs on later checks.
drift-check:
	@if [ ! -f data/reference.csv ] && [ ! -f data/drifted.csv ]; then \
		$(MAKE) generate-drift; \
	elif [ ! -f data/reference.csv ] || [ ! -f data/drifted.csv ]; then \
		echo "Missing one input. Restore it or run 'make generate-drift' to replace both." >&2; \
		exit 1; \
	fi
	$(PYTHON) -m src.drift_check
