# House Prices MLOps Platform

An end-to-end MLOps project that builds, evaluates, registers, deploys, and monitors a house price prediction model using the Kaggle **House Prices: Advanced Regression Techniques** dataset.

This project demonstrates a production-oriented machine learning lifecycle, including data validation, preprocessing, experiment tracking, model quality gates, model versioning, model promotion and rollback, API deployment, infrastructure monitoring, and data drift analysis.

## 1. Project Overview

The goal of this project is to develop a reproducible machine learning pipeline and deploy the selected model through a monitoring-enabled API service.

The project covers the following stages:

1. Data validation and preprocessing.
2. Model training and evaluation.
3. Experiment tracking using MLflow.
4. Model quality gate enforcement.
5. Model registration and version management.
6. Champion model promotion and rollback.
7. Prediction API development using FastAPI.
8. Containerized deployment using Docker Compose.
9. API and infrastructure monitoring using Prometheus and Grafana.
10. Data drift analysis using PSI and statistical hypothesis testing.

## 2. Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Experiment Tracking | MLflow |
| Model Serialization | skops |
| API | FastAPI, Uvicorn |
| Containerization | Docker, Docker Compose |
| Metrics Collection | Prometheus |
| Visualization | Grafana |
| Infrastructure Monitoring | cAdvisor |
| Statistical Analysis | SciPy |
| Version Control | Git, GitHub |

## 3. Dataset

This project uses the Kaggle **House Prices: Advanced Regression Techniques** dataset.

Dataset source:

https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data

The dataset contains information about residential properties and their corresponding sale prices.

### Dataset files

- `train.csv`: Training dataset containing property features and the target variable `SalePrice`.
- `test.csv`: Competition test dataset without the target variable.

Place both files in the `data/` directory:

```text
data/
├── train.csv
└── test.csv
```

The dataset is excluded from Git to avoid committing large source data files.

### Initial dataset characteristics

| Dataset | Rows | Columns |
|---|---:|---:|
| Training | 1,460 | 81 |
| Test | 1,459 | 80 |

The target variable is `SalePrice`.

## 4. Project Structure

```text
assignment-47-house-prices-mlops/
│
├── app/
│   └── main.py
│
├── deployment/
│   ├── mlflow.docker.db
│   └── mlruns/
│       └── 1/
│           └── models/
│               ├── <model-v1>/
│               ├── <model-v2>/
│               └── <model-v3>/
│
├── data/
│   ├── train.csv
│   └── test.csv
│
├── logs/
│
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/
│       ├── dashboards/
│       │   └── house-price-dashboard.json
│       └── provisioning/
│
├── reports/
│   ├── drift_report.csv
│   ├── drift_summary.json
│   ├── hgb_tuning_comparison.csv
│   ├── mlflow_model_comparison.csv
│   └── validation_predictions.csv
│
├── scripts/
│   ├── drift_report.py
│   ├── smoke_test.py
│   └── ...
│
├── src/
│   ├── config.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── train_mlflow.py
│   ├── prepare_data.py
│   ├── manage_model.py
│   └── ...
│
├── tests/
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── payload.json
├── requirements.txt
└── README.md
```

The `deployment/` directory contains the MLflow database and model artifacts required by the Docker deployment.

The `reports/` directory contains model evaluation, tuning, prediction, and drift analysis results.

### System Architecture

The following diagram illustrates the end-to-end architecture of the House Prices MLOps platform.

```text
                         HOUSE PRICES MLOPS SYSTEM
                                      │
                                      ▼
┌──────────────────────────────────────────────────────────────┐
│                    TRAINING ENVIRONMENT                       │
│                                                              │
│  Kaggle Dataset                                               │
│       │                                                      │
│       ▼                                                      │
│  Data Validation & Preprocessing                              │
│       │                                                      │
│       ▼                                                      │
│  Model Training & Evaluation                                  │
│       │                                                      │
│       ▼                                                      │
│  Quality Gate (MAE / RMSE / R²)                               │
│       │                                                      │
│       ▼                                                      │
│  MLflow Tracking & Model Registry                             │
│       │                                                      │
│       ▼                                                      │
│  Model Promotion / Rollback                                   │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                    DEPLOYMENT ENVIRONMENT                     │
│                                                              │
│  Deployment Bundle                                            │
│  ├── MLflow SQLite Database                                  │
│  └── Model Artifacts                                          │
│       │                                                      │
│       ▼                                                      │
│  FastAPI Prediction Service (Port 8000)                       │
│  ├── /health                                                  │
│  ├── /model-info                                              │
│  ├── /predict                                                 │
│  └── /metrics                                                 │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                   MONITORING ENVIRONMENT                      │
│                                                              │
│  FastAPI Metrics ──────────────┐                              │
│                                ▼                              │
│  cAdvisor ───────────────► Prometheus (Port 9090)             │
│                                │                              │
│                                ▼                              │
│                       Grafana Dashboard                       │
│                         (Port 3000)                            │
└──────────────────────────────────────────────────────────────┘
```

#### Architecture Components

| Component | Responsibility |
|---|---|
| Data Pipeline | Validates, preprocesses, and prepares house price data. |
| Training Pipeline | Trains models and evaluates them against quality gates. |
| MLflow | Tracks experiments and manages registered model versions. |
| Deployment Bundle | Packages the MLflow database and model artifacts for serving. |
| FastAPI | Serves predictions and exposes health and metrics endpoints. |
| Prometheus | Collects API and infrastructure metrics. |
| cAdvisor | Collects Docker container and cgroup metrics. |
| Grafana | Visualizes application and infrastructure monitoring data. |

**Deployment note:** MLflow tracking and model registration are performed in the training environment. The Docker deployment uses a packaged MLflow database and model artifacts mounted into the API container. MLflow is not deployed as a separate Docker Compose service.

## 5. Environment Setup

### Clone the repository

```bash
git clone https://github.com/14kadk/assignment-47-house-prices-mlops.git

cd assignment-47-house-prices-mlops
```

### Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### Prepare the dataset

Download the Kaggle dataset and place `train.csv` and `test.csv` inside the `data/` directory.

## 6. Data Validation and Preprocessing

The data pipeline performs validation before model training.

Validation includes:

- Rejecting empty datasets.
- Checking required columns.
- Checking missing target values.
- Rejecting non-positive target values.
- Checking missing and duplicated identifiers.
- Ensuring that usable features are available.

The preprocessing pipeline handles numerical and categorical features, including missing-value imputation and feature transformation.

Structural missing values are handled according to their meaning in the dataset rather than being treated as ordinary missing observations.

The preprocessing workflow also ensures that the validation dataset is transformed consistently with the training dataset.

A fixed random seed is used to improve reproducibility.

### Run the training pipeline

```bash
python src/train_mlflow.py
```

## 7. Model Training and Evaluation

Multiple regression models and configurations were evaluated.

The project uses **HistGradientBoostingRegressor** with target transformation as the final selected approach.

The target transformation uses a logarithmic transformation to help the model handle the distribution of house sale prices.

### Model quality gate

A model must satisfy all of the following conditions before it can be promoted:

| Metric | Acceptance Criteria |
|---|---:|
| MAE | <= 17,000 |
| RMSE | <= 30,000 |
| R² | >= 0.89 |

Models that fail the quality gate are not eligible for registration as production candidates.

### Quality Gate Rationale

The quality gate ensures that only models meeting the required prediction performance are eligible for registration and deployment.

The thresholds are defined as follows:

| Metric | Threshold | Rationale |
|---|---:|---|
| MAE | ≤ 17,000 | Limits the average absolute prediction error to approximately $17,000. |
| RMSE | ≤ 30,000 | Penalizes large prediction errors more heavily and helps control extreme deviations. |
| R² | ≥ 0.89 | Requires the model to explain at least 89% of the variance in the validation target. |

All three conditions must be satisfied for a model to pass the quality gate.

A model that fails any threshold is rejected from the registration and promotion process. This prevents models with insufficient validation performance from becoming production candidates.

These thresholds are project-specific acceptance criteria based on validation performance, not universal industry standards.

### Selected model comparison

| Model Version | MAE | RMSE | R² | Gate |
|---|---:|---:|---:|---|
| v1 | 15,645.26 | 28,197.08 | 0.8963 | Passed |
| v3 | 15,301.49 | 26,254.11 | 0.9101 | Passed |

The v3 model achieved the best recorded validation performance among the selected versions.

Additional tuning and comparison results are available in:

- `reports/hgb_tuning_comparison.csv`
- `reports/mlflow_model_comparison.csv`
- `reports/validation_predictions.csv`

**Evaluation note:** These metrics are based on the project's validation split. They do not represent evaluation against the competition's hidden Kaggle test labels.

## 8. MLflow Experiment Tracking and Model Registry

MLflow is used to track model experiments, parameters, metrics, and artifacts.

### Experiment

```text
House Prices Prediction
```

### Registered model

```text
HousePricePredictor
```

The model registry maintains model versions and supports champion alias management.

### Model URI

The API loads the model using the MLflow champion alias:

```text
models:/HousePricePredictor@champion
```

This allows the deployed application to load the currently designated champion model without hardcoding a specific model version.

### Model promotion and rollback

The project demonstrates model version management, including:

- Registering qualified models.
- Promoting a model version to the `champion` alias.
- Switching the alias to a previous version.
- Restoring the preferred champion version.

The final deployment bundle uses **HousePricePredictor v3** as its champion.

The deployment MLflow database and model artifacts are stored under `deployment/` and mounted into the API container.

The deployment bundle is mounted read-only to protect the packaged model registry state.

To change the champion model, update the alias in a writable MLflow environment, regenerate the deployment bundle, and restart the API using the updated bundle.

## 9. API Development

The prediction service is implemented using FastAPI.

### Available endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | API and model health status |
| `/model-info` | GET | Loaded model information |
| `/predict` | POST | Generate house price predictions |
| `/metrics` | GET | Expose Prometheus metrics |
| `/docs` | GET | Interactive API documentation |

### Run the API locally

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

API documentation:

http://localhost:8000/docs

### Prediction example

The API expects a complete feature payload matching the model's input schema.

An example payload is available in:

```text
payload.json
```

Example request:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d @payload.json
```

The API returns the predicted sale price and model metadata.

Invalid input is rejected with an HTTP 422 response.

## 10. Docker Deployment

The project uses Docker Compose to run the API and monitoring infrastructure.

### Services

| Service | Purpose | Port |
|---|---|---:|
| House Price API | Prediction service | 8000 |
| Prometheus | Metrics collection | 9090 |
| Grafana | Monitoring dashboard | 3000 |
| cAdvisor | Container and cgroup metrics | 8081 |

### Start the deployment

Make sure Docker Desktop or Docker Engine with Docker Compose is running.

From the project root:

```bash
docker compose up -d --build
```

### Check service status

```bash
docker compose ps
```

### View service logs

```bash
docker compose logs -f
```

### Stop the deployment

```bash
docker compose down
```

The deployment bundle is included in the repository so the API can load the packaged MLflow champion model without requiring a new training run.

The Docker configuration uses the deployment-specific MLflow database and model artifacts.

## 11. Deployment Smoke Test

A smoke test is provided to verify the deployed API.

Run:

```bash
python scripts/smoke_test.py
```

The test covers:

1. API health and model availability.
2. MLflow model registry information.
3. Valid prediction requests.
4. Invalid input rejection with HTTP 422.
5. Prometheus metrics endpoint availability.

### Verified result

```text
HOUSE PRICE API - SMOKE TEST

[PASS] API health and model availability
[PASS] MLflow model registry information
[PASS] Valid prediction request
[PASS] Invalid input rejected with HTTP 422
[PASS] Prometheus metrics endpoint

SMOKE TEST SUMMARY

Passed: 5
Failed: 0
```

The verified deployment loaded `HousePricePredictor` version 3 and returned a valid prediction.

## 12. Logging and Monitoring

The API exposes Prometheus metrics for monitoring application behavior.

### Application metrics

The monitoring implementation includes:

- `api_requests_total`: Total API requests.
- `model_predictions_total`: Prediction outcomes.
- API request latency histogram.

The API also records request and prediction logs.

```text
logs/
├── requests.jsonl
└── predictions.jsonl
```

These logs use JSON Lines format to support structured inspection and further analysis.

### Prometheus

Prometheus collects metrics from the API and cAdvisor.

Prometheus configuration:

```text
monitoring/prometheus.yml
```

Access the Prometheus interface:

http://localhost:9090

The API and cAdvisor targets were verified as healthy.

### Grafana

Grafana provides a dashboard named:

```text
House Price MLOps Monitoring
```

Access Grafana:

http://localhost:3000

The provisioned dashboard contains eight panels:

1. Total API Requests.
2. Prediction Count.
3. API Request Rate.
4. API Latency (p95).
5. Prediction Success vs Error.
6. Model Prediction Activity.
7. Docker Aggregate CPU Usage.
8. Docker Aggregate Memory Usage.

### cAdvisor monitoring limitation

The project uses cAdvisor to collect container and cgroup metrics.

In the tested Docker Desktop/WSL2 environment, the available CPU and memory metrics represent aggregate Docker cgroup resource usage rather than reliable resource consumption for each individual application container.

Therefore, the dashboard labels these panels as **Docker Aggregate CPU Usage** and **Docker Aggregate Memory Usage**.

This limitation is documented rather than presenting aggregate metrics as per-container measurements.

## 13. Data Drift Analysis

The project includes a drift analysis pipeline to evaluate changes in feature distributions.

Run:

```bash
python scripts/drift_report.py
```

The analysis compares a reference dataset against two evaluation scenarios:

- Normal scenario.
- Simulated drift scenario.

### Features analyzed

| Feature | Type |
|---|---|
| OverallQual | Numerical |
| GrLivArea | Numerical |
| TotalBsmtSF | Numerical |
| GarageArea | Numerical |
| YearBuilt | Numerical |
| Neighborhood | Categorical |
| HouseStyle | Categorical |

### Detection methods

**Population Stability Index (PSI)** is used to measure distribution changes.

| PSI | Interpretation |
|---|---|
| PSI < 0.10 | Low |
| 0.10 <= PSI < 0.20 | Moderate |
| PSI >= 0.20 | High |

Statistical tests are also applied:

- Kolmogorov-Smirnov test for numerical features.
- Chi-square test for categorical features.

P-values are adjusted using the Bonferroni correction to account for multiple statistical tests.

The significance level is set to 0.05.

### Drift detection results

The analysis produced the following summary:

| Metric | Normal Scenario | Simulated Drift |
|---|---:|---:|
| Features analyzed | 7 | 7 |
| High PSI features | 0 | 5 |
| Statistically significant tests | 0 | 6 |

### Feature-level PSI comparison

| Feature | Normal PSI | Drift PSI | Drift Status |
|---|---:|---:|---|
| OverallQual | 0.019880 | 0.680414 | High |
| GrLivArea | 0.021966 | 0.545169 | High |
| TotalBsmtSF | 0.026242 | 0.026242 | Low |
| GarageArea | 0.028626 | 0.303977 | High |
| YearBuilt | 0.042718 | 0.705342 | High |
| Neighborhood | 0.056120 | 0.939024 | High |
| HouseStyle | 0.009379 | 0.192181 | Moderate |

The normal scenario produced no high PSI features and no statistically significant tests.

In the simulated drift scenario, five features showed high PSI values and six features showed statistically significant distribution changes after Bonferroni correction.

`TotalBsmtSF` remained stable in both scenarios, demonstrating that the analysis does not automatically classify every feature as drifted.

### Generated reports

The analysis generates:

```text
reports/
├── drift_report.csv
└── drift_summary.json
```

**Important:** The drift scenario is simulated for testing the detection pipeline. It does not represent observed production drift or real-world changes in incoming production traffic.

## 14. Final Deployment Configuration

The final verified deployment uses:

| Component | Configuration |
|---|---|
| Registered model | HousePricePredictor |
| Champion version | v3 |
| Model algorithm | HistGradientBoosting |
| Target transformation | Logarithmic transformation |
| MAE | 15,301.49 |
| RMSE | 26,254.11 |
| R² | 0.9101 |
| Quality gate | Passed |
| API framework | FastAPI |
| Container orchestration | Docker Compose |
| Monitoring | Prometheus and Grafana |
| Infrastructure metrics | cAdvisor |

The model is loaded through the MLflow champion alias:

```text
models:/HousePricePredictor@champion
```

## 15. Limitations

The following limitations apply to this implementation:

1. **Validation scope:** Model evaluation uses a local validation split. It does not represent performance on the hidden Kaggle competition test labels.
2. **Simulated drift:** Drift detection is evaluated using controlled synthetic distribution changes, not actual production traffic.
3. **Infrastructure monitoring:** cAdvisor metrics in Docker Desktop/WSL2 are aggregate Docker cgroup measurements, not reliable per-container measurements.
4. **Deployment environment:** The project demonstrates local containerized deployment. It has not been deployed to a cloud production environment.
5. **Model retraining:** Automated production retraining and continuous deployment are outside the current implementation scope.

## 16. Future Improvements

Potential improvements include:

- Deploying the application to a cloud environment.
- Implementing automated model retraining workflows.
- Integrating CI/CD for automated testing and deployment.
- Adding production data collection and continuous drift monitoring.
- Improving infrastructure observability with more granular resource metrics.
- Implementing automated model performance evaluation using production feedback.

### Production Considerations

If this system were deployed in a real production environment, I would strengthen its security by implementing authentication and role-based access control for administrative endpoints, enforcing HTTPS, and securely managing secrets. I would also integrate Alertmanager with Prometheus to send notifications when API errors, latency, resource usage, or data drift exceed defined thresholds. Model retraining would be scheduled based on data availability and monitoring results, with every new dataset version tracked to ensure reproducibility. Additionally, I would introduce data versioning, automated model validation, and a controlled deployment strategy with rollback capabilities to minimize production risks. Finally, I would improve monitoring by tracking prediction quality against actual outcomes once ground-truth data becomes available.

## 17. Project Evidence

The following screenshots document the implementation and validation of this House Prices MLOps project.

### 1. Data Preparation and Model Development

**Data preprocessing**

![Data Preparation](docs/screenshots/01-data-preparation.png)

**Model comparison**

![Model Comparison](docs/screenshots/02-model-comparison.png)

**Quality Gate Passed**

![Quality Gate Passed](docs/screenshots/02b-quality-gate-passed.png)

**Quality gate rejection**

![Quality Gate Rejected](docs/screenshots/03-quality-gate-rejected.png)

### 2. MLflow Experiment Tracking and Model Registry

**Experiment tracking**

![MLflow Experiment](docs/screenshots/04-mlflow-experiment.png)

**Model registry and champion alias**

![Model Registry](docs/screenshots/05-model-registry-champion-alias.png)

### 3. Model Promotion and Rollback

**Model promotion**

![Model Promotion](docs/screenshots/06-model-promotion.png)

**Model rollback**

![Model Rollback](docs/screenshots/07-model-rollback.png)

### 4. API Deployment and Docker

**API health**

![API Health](docs/screenshots/08a-api-health.png)

**API model information**

![API Model Info](docs/screenshots/08b-api-model-info.png)

**Docker Compose services**

![Docker Compose](docs/screenshots/09a-docker-compose.png)

**Smoke test**

![Smoke Test](docs/screenshots/09b-smoke-test.png)

### 5. Logging and Monitoring

**Structured JSON logs**

![JSON Logs](docs/screenshots/10-json-logs.png)

**Prometheus targets**

![Prometheus Targets](docs/screenshots/11-prometheus-targets.png)

**Grafana dashboard**

![Grafana Overview](docs/screenshots/12-grafana-overview.png)

### 6. Data Drift Detection

**Normal data scenario**

![Normal Drift Report](docs/screenshots/13-drift-normal.png)

**Simulated drift scenario**

![Drift Detected](docs/screenshots/14-drift-detected.png)

The drift scenario uses simulated shifted data to demonstrate how the monitoring process identifies feature distribution changes. It does not represent confirmed production drift.

### 7. GitHub Repository

![GitHub Repository](docs/screenshots/15-github-overview.png)

## 18. Author

**Akbar Dwi Kurniawan**

GitHub: https://github.com/14kadk

---

This project was developed as an end-to-end MLOps portfolio implementation, demonstrating practical machine learning engineering workflows from data preparation and model development to deployment, monitoring, and drift analysis.