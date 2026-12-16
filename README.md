# House Prices MLOps Platform

An end-to-end MLOps project that builds, evaluates, registers, deploys, and monitors a house price prediction model using the Kaggle **House Prices: Advanced Regression Techniques** dataset.

The project demonstrates a production-oriented machine learning lifecycle, including data validation, experiment tracking, model quality gates, model versioning, rollback, API deployment, monitoring, and data drift analysis.

## Project Overview

The platform covers the following workflow:

1. Validate and preprocess tabular data.
2. Train and evaluate multiple machine learning models.
3. Track experiments and metrics with MLflow.
4. Apply quality gates before model registration.
5. Register and manage model versions using MLflow Model Registry.
6. Serve predictions through a FastAPI application.
7. Deploy the application and monitoring stack with Docker Compose.
8. Monitor API performance and prediction activity.
9. Generate statistical data drift reports.

## Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.11 |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Experiment tracking | MLflow |
| API | FastAPI |
| API server | Uvicorn |
| Containerization | Docker, Docker Compose |
| Metrics | Prometheus |
| Visualization | Grafana |
| Container monitoring | cAdvisor |
| Statistical analysis | SciPy |

## Dataset

**Kaggle:** [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)

Download the competition dataset and place the following files in the `data/` directory:

```text
data/
├── train.csv
└── test.csv
```

The training dataset contains the target column `SalePrice`. The competition test dataset does not contain target labels.

Dataset files are stored locally and excluded from version control.

## Project Structure

```text
assignment-47-house-prices-mlops/
├── app/
│   └── main.py
├── deployment/
│   ├── mlflow.docker.db
│   └── mlruns/
│       └── 1/models/
│           ├── <v1-model-id>/artifacts/
│           ├── <v2-model-id>/artifacts/
│           └── <v3-model-id>/artifacts/
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/
│       ├── dashboards/
│       └── provisioning/
├── reports/
├── scripts/
├── src/
├── tests/
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── payload.json
├── requirements.txt
└── README.md
```

Additional generated files, local databases, and runtime artifacts may be present but are excluded from version control where appropriate.

## Environment Setup

### 1. Clone the repository

```bash
git clone https://github.com/14kadk/assignment-47-house-prices-mlops.git
cd assignment-47-house-prices-mlops
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download `train.csv` and `test.csv` from Kaggle and place them in `data/`.

## Model Training

Run the MLflow training pipeline:

```bash
python src/train_mlflow.py
```

The pipeline performs data validation, preprocessing, model training, evaluation, and quality-gate checks.

### Data validation

The pipeline checks, among other things:

- Dataset is not empty.
- Required columns are available.
- IDs are not missing or duplicated.
- Target values are not missing.
- Target values are positive.
- At least one feature column is available.

A fixed random seed is used to support reproducibility.

### Model quality gates

A model must satisfy all configured validation thresholds before it can be registered.

| Metric | Acceptance threshold |
|---|---:|
| MAE | ≤ 17,000 |
| RMSE | ≤ 30,000 |
| R² | ≥ 0.89 |

Models that fail the quality gate are not promoted to the model registry.

### Champion model

The best validated model is managed through MLflow Model Registry under:

- Registered model: `HousePricePredictor`
- Model alias: `champion`

The deployment loads the model through the registry alias:

```text
models:/HousePricePredictor@champion
```

### Model comparison

The current best model is **HistGradientBoosting with log-transformed target values**.

| Model version | MAE | RMSE | R² |
|---|---:|---:|---:|
| v1 | 15,645.26 | 28,197.08 | 0.8963 |
| v3 | 15,301.49 | 26,254.11 | 0.9101 |

Version 3 improved upon version 1 across all three validation metrics.

These results are from the project's validation split, not from the Kaggle competition test dataset.

### Model Versioning and Rollback

The project uses MLflow Model Registry aliases to manage model versions.

The `champion` alias identifies the model version loaded by the API.

For a writable MLflow tracking database, the alias can be updated using the MLflow client:

```python
from mlflow import MlflowClient

client = MlflowClient()

client.set_registered_model_alias(
    name="HousePricePredictor",
    alias="champion",
    version="1",
)
```

The deployment bundle is mounted as read-only in Docker Compose. Therefore, alias changes must be performed in a writable MLflow environment before regenerating the deployment bundle.

After updating the bundle, restart the API service:

```bash
docker compose up -d --force-recreate house-price-api
```

Verify the active model using:

```text
GET /health
```

The rollback workflow was tested by switching the champion alias from version 3 to version 1 and restoring version 3. The deployed API successfully loaded the selected model versions.

## API and Docker Deployment

The application is served through FastAPI and deployed using Docker Compose.

Start the platform:

```bash
docker compose up -d --build
```

Check service status:

```bash
docker compose ps
```

The Compose stack contains four services:

| Service | Purpose | Port |
|---|---|---:|
| house-price-api | Prediction API | 8000 |
| Prometheus | Metrics collection | 9090 |
| Grafana | Monitoring dashboards | 3000 |
| cAdvisor | Container resource metrics | 8081 |

### API endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Application health and loaded model information |
| `/model-info` | GET | Model registry and version information |
| `/predict` | POST | Generate a house price prediction |
| `/metrics` | GET | Expose Prometheus metrics |

Interactive API documentation:

```text
http://localhost:8000/docs
```

### Example prediction request

The `/predict` endpoint accepts a feature payload using the application's expected input schema.

Example:

```json
{
  "features": {
    "MSSubClass": 60,
    "MSZoning": "RL"
  }
}
```

This is a shortened illustration only. A valid prediction request must include the complete set of required model features.

### Deployment Bundle

The repository includes a deployment bundle containing:

- An MLflow tracking and model registry database.
- Model artifacts for registered versions 1, 2, and 3.
- The `champion` alias pointing to model version 3.

The bundle is stored under `deployment/` and is included in version control to support reproducible deployment from a fresh repository clone.

The Docker Compose API service mounts the deployment database and model artifacts as read-only volumes:

```yaml
volumes:
  - ./deployment/mlflow.docker.db:/app/mlflow.docker.db:ro
  - ./deployment/mlruns:/app/mlruns:ro
  - ./logs:/app/logs
```

This allows the API to load the registered champion model without requiring the original local MLflow database or the complete local `mlruns/` directory.

**Important:** The deployment registry is mounted read-only. To change the deployed champion alias, update the registry in a writable environment, regenerate the deployment bundle, and redeploy the services.

## Smoke Testing

Run the API smoke test:

```bash
python scripts/smoke_test.py
```

The test suite verifies:

1. API health and model availability.
2. MLflow model registry information.
3. Successful prediction with valid input.
4. Rejection of invalid input with HTTP 422.
5. Prometheus metrics endpoint availability.

Expected result:

```text
Passed: 5
Failed: 0
Total : 5

RESULT: ALL TESTS PASSED
```

## Logging and Monitoring

### Structured request logging

The API records request information in JSON Lines format.

Request logs:

```text
logs/requests.jsonl
```

Prediction logs:

```text
logs/predictions.jsonl
```

Request records include:

- Timestamp
- Request ID
- HTTP method
- Request path
- HTTP status code
- Request duration in milliseconds

### Prometheus

Prometheus collects API metrics, including:

- Total API requests
- Model prediction counts
- Request latency
- Successful and unsuccessful requests

Prometheus interface:

```text
http://localhost:9090
```

### Grafana

Grafana provides an operational dashboard with eight monitoring panels:

1. Total API Requests
2. Prediction Count
3. API Request Rate
4. API Latency (p95)
5. Prediction Success vs Error
6. Model Prediction Activity
7. Docker Aggregate Memory Usage
8. Docker Aggregate CPU Usage

Grafana interface:

```text
http://localhost:3000
```

The dashboard is provisioned from the repository's monitoring configuration.

### cAdvisor environment limitation

In the Docker Desktop/WSL2 environment used during development, cAdvisor exposes aggregate Docker cgroup resource metrics rather than reliable per-container resource metrics.

The dashboard therefore displays aggregate Docker CPU and memory usage. This limitation is documented rather than presenting aggregate measurements as individual container measurements.

## Data Drift Analysis

Run the drift report:

```bash
python scripts/drift_report.py
```

The script compares a reference dataset with normal and simulated drift scenarios.

It evaluates seven features:

**Numerical features**
- `OverallQual`
- `GrLivArea`
- `TotalBsmtSF`
- `GarageArea`
- `YearBuilt`

**Categorical features**
- `Neighborhood`
- `HouseStyle`

### Statistical methods

| Method | Purpose |
|---|---|
| Population Stability Index (PSI) | Measures feature distribution changes |
| Kolmogorov-Smirnov test | Tests numerical distribution differences |
| Chi-square test | Tests categorical distribution differences |
| Bonferroni correction | Adjusts p-values for multiple statistical tests |

### PSI interpretation

| PSI | Interpretation |
|---|---|
| Below 0.10 | Low drift |
| 0.10–0.20 | Moderate drift |
| 0.20 or above | High drift |

### Generated reports

```text
reports/
├── drift_report.csv
└── drift_summary.json
```

**Important:** The drift scenario is deliberately simulated to test the detection workflow. It does not represent observed production drift.

## Current Model Results

The current registered champion is:

| Property | Value |
|---|---|
| Model | HousePricePredictor |
| Champion version | 3 |
| Algorithm | HistGradientBoosting |
| Target transformation | log1p |
| Validation MAE | 15,301.49 |
| Validation RMSE | 26,254.11 |
| Validation R² | 0.9101 |
| Quality gate | Passed |

## Project Limitations

- Model evaluation is based on a validation split; the Kaggle test dataset has no target labels.
- Drift detection currently uses a simulated drift scenario rather than a continuous production data stream.
- cAdvisor resource monitoring is aggregate in the current Docker Desktop/WSL2 environment.
- The project demonstrates a local Docker-based deployment rather than a cloud-hosted production service.

## Future Improvements

- Automated scheduled retraining.
- Protected administrative model-management endpoints.
- Production data drift monitoring and alerting.
- Cloud deployment and centralized artifact storage.
- Automated integration testing in CI/CD.

## Author

**Akbar Dwi Kurniawan**

GitHub: [14kadk](https://github.com/14kadk)