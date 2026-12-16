
import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from mlflow import MlflowClient
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
LOG_DIR = ROOT_DIR / "logs"

LOG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SRC_DIR))
os.chdir(ROOT_DIR)

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:///mlflow.db",
)

MODEL_NAME = "HousePricePredictor"
MODEL_ALIAS = "champion"
MODEL_URI = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            LOG_DIR / "api.log",
            encoding="utf-8",
        ),
    ],
)

logger = logging.getLogger("house_price_api")

REQUEST_COUNT = Counter(
    "api_requests_total",
    "Total number of API requests",
    ["method", "endpoint", "status"],
)

REQUEST_LATENCY = Histogram(
    "api_request_duration_seconds",
    "API request processing duration",
    ["method", "endpoint"],
)

PREDICTION_COUNT = Counter(
    "model_predictions_total",
    "Total number of model predictions",
    ["model_name", "model_version", "status"],
)


class PredictionRequest(BaseModel):
    features: dict = Field(
        ...,
        description="Karakteristik rumah sesuai fitur dataset House Prices.",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    champion = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS,
    )

    model = mlflow.pyfunc.load_model(MODEL_URI)

    input_schema = model.metadata.get_input_schema()

    if input_schema is None:
        raise RuntimeError("Model tidak memiliki input signature.")

    app.state.model = model
    app.state.model_name = MODEL_NAME
    app.state.feature_names = input_schema.input_names()
    app.state.model_version = champion.version
    app.state.model_run_id = champion.run_id

    logger.info(
        "Model loaded | name=%s | version=%s | run_id=%s",
        MODEL_NAME,
        champion.version,
        champion.run_id,
    )

    yield


app = FastAPI(
    title="House Price Prediction API",
    description="House price prediction using an MLflow registered model.",
    version="1.0.0",
    lifespan=lifespan,
)



@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())
    start_time = time.perf_counter()

    request.state.request_id = request_id
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response

    except Exception:
        logger.exception(
            "Unhandled request error | request_id=%s",
            request_id,
        )
        raise

    finally:
        duration = time.perf_counter() - start_time
        endpoint = request.url.path

        REQUEST_COUNT.labels(
            request.method,
            endpoint,
            str(status_code),
        ).inc()

        REQUEST_LATENCY.labels(
            request.method,
            endpoint,
        ).observe(duration)

        log_record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "method": request.method,
            "path": endpoint,
            "status_code": status_code,
            "duration_ms": round(duration * 1000, 2),
        }

        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)

            with open(
                LOG_DIR / "requests.jsonl",
                "a",
                encoding="utf-8",
            ) as log_file:
                log_file.write(
                    json.dumps(log_record) + "\n"
                )

            logger.info(json.dumps(log_record))

        except Exception:
            logger.exception(
                "Failed to write request log | request_id=%s",
                request_id,
            )



@app.get("/health")
async def health():
    model = getattr(app.state, "model", None)

    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None,
        "model_name": getattr(app.state, "model_name", None),
        "model_version": getattr(app.state, "model_version", None),
        "model_run_id": getattr(app.state, "model_run_id", None),
    }


@app.get("/model-info")
def model_info():
    return {
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "model_version": app.state.model_version,
        "run_id": app.state.model_run_id,
    }


@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.post("/predict")
def predict(
    http_request: Request,
    payload: PredictionRequest,
):
    request_id = http_request.state.request_id
    features = payload.features

    expected_features = set(app.state.feature_names)
    provided_features = set(features.keys())

    missing_features = sorted(
        expected_features - provided_features
    )

    unexpected_features = sorted(
        provided_features - expected_features
    )

    if missing_features or unexpected_features:
        PREDICTION_COUNT.labels(
            MODEL_NAME,
            str(app.state.model_version),
            "invalid_input",
        ).inc()

        raise HTTPException(
            status_code=422,
            detail={
                "message": "Input features tidak sesuai dengan model.",
                "missing_features": missing_features,
                "unexpected_features": unexpected_features,
            },
        )

    input_data = pd.DataFrame(
        [features],
        columns=app.state.feature_names,
    )

    numeric_columns = input_data.select_dtypes(
        include=["number"]
    ).columns

    input_data[numeric_columns] = input_data[
        numeric_columns
    ].astype("float64")

    start_time = time.perf_counter()

    try:
        prediction = app.state.model.predict(input_data)

        predicted_price = float(
            np.asarray(prediction).reshape(-1)[0]
        )

        prediction_latency = (
            time.perf_counter() - start_time
        )

        PREDICTION_COUNT.labels(
            MODEL_NAME,
            str(app.state.model_version),
            "success",
        ).inc()

        log_record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "model_name": MODEL_NAME,
            "model_version": app.state.model_version,
            "prediction": round(predicted_price, 2),
            "prediction_latency_ms": round(
                prediction_latency * 1000,
                2,
            ),
            "status": "success",
        }

        with open(
            LOG_DIR / "predictions.jsonl",
            "a",
            encoding="utf-8",
        ) as log_file:
            log_file.write(
                json.dumps(log_record) + "\n"
            )

        logger.info(
            "Prediction completed | request_id=%s | version=%s | prediction=%.2f",
            request_id,
            app.state.model_version,
            predicted_price,
        )

    except Exception as error:
        PREDICTION_COUNT.labels(
            MODEL_NAME,
            str(app.state.model_version),
            "error",
        ).inc()

        logger.exception(
            "Prediction failed | request_id=%s",
            request_id,
        )

        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(error)}",
        ) from error

    return {
        "predicted_sale_price": round(predicted_price, 2),
        "currency": "USD",
        "model_name": MODEL_NAME,
        "model_version": app.state.model_version,
    }
