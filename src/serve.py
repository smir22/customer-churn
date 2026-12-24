import logging
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from src.config import MODEL_ALIAS, MODEL_NAME, get_tracking_uri
from src.features import FEATURE_NAMES, SAMPLE_ROW

logger = logging.getLogger(__name__)


class CustomerFeatures(BaseModel):
    # Reject missing values, unexpected columns and strings passed as numbers.
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    call_failure: int = Field(ge=0)
    complains: int = Field(ge=0, le=1)
    subscription_length: int = Field(ge=0)
    charge_amount: int = Field(ge=0)
    seconds_of_use: int = Field(ge=0)
    frequency_of_use: int = Field(ge=0)
    frequency_of_sms: int = Field(ge=0)
    distinct_called_numbers: int = Field(ge=0)
    tariff_plan: int = Field(ge=1, le=2)
    status: int = Field(ge=1, le=2)
    age: int = Field(gt=0)
    customer_value: float = Field(ge=0)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: CustomerFeatures = Field(examples=[SAMPLE_ROW])


def predict_churn(model: mlflow.pyfunc.PyFuncModel, features: CustomerFeatures) -> int:
    # Use the training column order even if the JSON keys arrive in a different order.
    customer = features.model_dump()
    row = pd.DataFrame([customer], columns=FEATURE_NAMES)
    predictions = model.predict(row)
    if len(predictions) != 1 or predictions[0] not in (0, 1):
        raise ValueError("Expected one churn prediction of 0 or 1.")

    predicted_churn = int(predictions[0])
    return predicted_churn


def check_model_ready(model: mlflow.pyfunc.PyFuncModel) -> bool:
    # Test the same prediction path a real customer request uses.
    try:
        sample_customer = CustomerFeatures(**SAMPLE_ROW)
        predict_churn(model, sample_customer)
    except Exception as error:
        logger.warning(f"Model failed the readiness check: {error}")
        return False

    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Resolve the alias once at startup. Restart the API to pick up a new promotion.
    tracking_uri = get_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    model = mlflow.pyfunc.load_model(model_uri)

    # Warm up the model. A failed prediction can be retried by the next readiness probe.
    app.state.model = model
    app.state.ready = check_model_ready(model)
    yield


app = FastAPI(title="Customer Churn API", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    # Liveness only checks whether the API is responding.
    return {"status": "ok"}


@app.get("/ready")
def readiness(request: Request) -> dict[str, str]:
    # Recheck the loaded model without downloading it from MLflow again.
    model = request.app.state.model
    ready = check_model_ready(model)
    request.app.state.ready = ready
    if not ready:
        raise HTTPException(status_code=503, detail="Model is not ready")

    return {"status": "ready"}


@app.post("/predict")
def predict(payload: PredictionRequest, request: Request) -> dict[str, int]:
    if not request.app.state.ready:
        raise HTTPException(status_code=503, detail="Model is not ready")

    model = request.app.state.model
    predicted_churn = predict_churn(model, payload.features)
    return {"prediction": predicted_churn}
