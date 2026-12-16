
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "train.csv"

BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://localhost:8000",
)

MODEL_NAME = "HousePricePredictor"

passed = 0
failed = 0


def check(condition, description):
    global passed, failed

    if condition:
        passed += 1
        print(f"[PASS] {description}")
    else:
        failed += 1
        print(f"[FAIL] {description}")


def request_api(path, method="GET", payload=None):
    url = f"{BASE_URL}{path}"

    data = None
    headers = {}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = Request(
        url,
        data=data,
        headers=headers,
        method=method,
    )

    try:
        with urlopen(request, timeout=30) as response:
            body = response.read().decode("utf-8")
            return response.status, body

    except HTTPError as error:
        body = error.read().decode("utf-8")
        return error.code, body

    except URLError as error:
        raise RuntimeError(
            f"Cannot connect to API: {error}"
        ) from error


def load_sample_payload():
    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    data = pd.read_csv(DATA_PATH, nrows=1)

    data = data.drop(
        columns=["Id", "SalePrice"],
        errors="ignore",
    )

    if data.empty:
        raise ValueError("No sample data available.")

    sample = data.iloc[0].to_dict()

    features = {}

    for name, value in sample.items():
        if pd.isna(value):
            features[name] = None
        elif hasattr(value, "item"):
            features[name] = value.item()
        else:
            features[name] = value

    return {"features": features}


def main():
    global passed, failed
    print("=" * 60)
    print("HOUSE PRICE API - SMOKE TEST")
    print("=" * 60)
    print(f"API URL: {BASE_URL}")

    try:
        # 1. Health check
        status, body = request_api("/health")
        health = json.loads(body)

        health_ok = (
            status == 200
            and health.get("status") == "healthy"
            and health.get("model_loaded") is True
        )

        check(health_ok, "API health and model availability")

        if not health_ok:
            raise RuntimeError(
                f"API health check failed: {health}"
            )

        # 2. Model information
        status, body = request_api("/model-info")
        model_info = json.loads(body)

        model_ok = (
            status == 200
            and model_info.get("model_name") == MODEL_NAME
            and model_info.get("model_alias") == "champion"
            and model_info.get("model_version")
            == health.get("model_version")
            and model_info.get("run_id")
            == health.get("model_run_id")
        )

        check(model_ok, "MLflow model registry information")

        if not model_ok:
            raise RuntimeError(
                f"Model information mismatch: {model_info}"
            )

        print(
            f"       Loaded model: {MODEL_NAME} "
            f"v{health['model_version']}"
        )

        # 3. Valid prediction
        payload = load_sample_payload()

        status, body = request_api(
            "/predict",
            method="POST",
            payload=payload,
        )

        prediction = json.loads(body)

        prediction_ok = (
            status == 200
            and isinstance(
                prediction.get("predicted_sale_price"),
                (int, float),
            )
            and prediction["predicted_sale_price"] > 0
            and prediction.get("model_version")
            == health.get("model_version")
            and prediction.get("currency") == "USD"
        )

        check(prediction_ok, "Valid prediction request")

        if prediction_ok:
            print(
                "       Predicted price: "
                f"${prediction['predicted_sale_price']:,.2f}"
            )

        # 4. Invalid prediction
        status, body = request_api(
            "/predict",
            method="POST",
            payload={"features": {}},
        )

        check(
            status == 422,
            "Invalid input rejected with HTTP 422",
        )

        # 5. Prometheus metrics
        status, body = request_api("/metrics")

        metrics_ok = (
            status == 200
            and "api_requests_total" in body
            and "model_predictions_total" in body
            and "api_request_duration_seconds" in body
        )

        check(metrics_ok, "Prometheus metrics endpoint")

    except Exception as error:
        print(f"\nSmoke test error: {error}")
        failed += 1

    print("\n" + "=" * 60)
    print("SMOKE TEST SUMMARY")
    print("=" * 60)
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total : {passed + failed}")

    if failed:
        print("\nRESULT: FAILED")
        sys.exit(1)

    print("\nRESULT: ALL TESTS PASSED")


if __name__ == "__main__":
    main()
