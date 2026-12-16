
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from config import QUALITY_GATE, RANDOM_STATE, VALIDATION_SIZE
from data import load_training_data
from mlflow.models import infer_signature
from preprocessing import HouseDataImputer
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


EXPERIMENT_NAME = "House Prices Prediction"
REGISTERED_MODEL_NAME = "HousePricePredictor"
TRACKING_URI = "sqlite:///mlflow.db"

BASELINE_METRICS = {
    "mae": 15645.259011605216,
    "rmse": 28197.078056953353,
    "r2": 0.8963440159552887,
}

TRUSTED_TYPES = [
    "preprocessing.HouseDataImputer",
    "numpy.dtype",
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


def build_pipeline(numeric_features, categorical_features, params):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        sparse_threshold=0.0,
    )

    pipeline = Pipeline([
        ("custom_imputer", HouseDataImputer()),
        ("preprocessor", preprocessor),
        ("model", HistGradientBoostingRegressor(
            **params,
            random_state=RANDOM_STATE,
        )),
    ])

    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def evaluate_model(y_true, predictions):
    return {
        "mae": mean_absolute_error(y_true, predictions),
        "rmse": np.sqrt(mean_squared_error(y_true, predictions)),
        "r2": r2_score(y_true, predictions),
    }


def check_quality_gate(metrics):
    return (
        metrics["mae"] <= QUALITY_GATE["mae_max"]
        and metrics["rmse"] <= QUALITY_GATE["rmse_max"]
        and metrics["r2"] >= QUALITY_GATE["r2_min"]
    )


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_training_data()

    X = df.drop(columns=["Id", "SalePrice"])
    y = df["SalePrice"]

    integer_columns = X.select_dtypes(
        include=["int", "int64", "int32"]
    ).columns

    X[integer_columns] = X[integer_columns].astype("float64")

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )

    numeric_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    categorical_features.append("MSSubClass")
    numeric_features.remove("MSSubClass")

    parameter_space = {
    "max_iter": [300, 400, 500, 600, 800],
    "learning_rate": [0.02, 0.03, 0.05, 0.07, 0.1],
    "max_leaf_nodes": [10, 15, 20, 25, 31, 40],
    "l2_regularization": [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    "min_samples_leaf": [10, 15, 20, 30, 40],
    "max_bins": [128, 160, 200, 255],
    }

    trials = list(ParameterSampler(
    parameter_space,
    n_iter=40,
    random_state=43,
    ))

    results = []

    for trial_number, params in enumerate(trials, start=1):
        print(f"\nTraining tuning trial {trial_number}/12")
        print("Parameters:", params)

        model = build_pipeline(
            numeric_features,
            categorical_features,
            params,
        )

        with mlflow.start_run(
            run_name=f"HGB Log Target Tuning {trial_number:02d}"
        ) as run:

            model.fit(X_train, y_train)

            predictions = model.predict(X_val)
            metrics = evaluate_model(y_val, predictions)
            passed = check_quality_gate(metrics)

            mlflow.log_params({
                "model_name": "HistGradientBoosting Log Target",
                "target_transformation": "log1p",
                "validation_size": len(X_val),
                "validation_fraction": VALIDATION_SIZE,
                "random_state": RANDOM_STATE,
                "tuning_trial": trial_number,
                **params,
            })

            mlflow.log_metrics(metrics)

            mlflow.set_tags({
                "quality_gate": "PASSED" if passed else "FAILED",
                "algorithm": "HistGradientBoosting",
                "dataset": "House Prices",
                "experiment_type": "hyperparameter_tuning",
            })

            signature_input = X_val.head(3)
            signature_output = model.predict(signature_input)

            signature = infer_signature(
                signature_input,
                signature_output,
            )

            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                signature=signature,
                input_example=signature_input,
                skops_trusted_types=TRUSTED_TYPES,
            )

            results.append({
                "trial": trial_number,
                "run_id": run.info.run_id,
                **params,
                **metrics,
                "quality_gate": "PASSED" if passed else "FAILED",
            })

            print(
                f"MAE: {metrics['mae']:,.2f} | "
                f"RMSE: {metrics['rmse']:,.2f} | "
                f"R2: {metrics['r2']:.4f} | "
                f"Gate: {'PASSED' if passed else 'FAILED'}"
            )

    comparison = pd.DataFrame(results).sort_values(
        ["mae", "rmse"],
    ).reset_index(drop=True)

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    comparison.to_csv(
        reports_dir / "hgb_tuning_comparison.csv",
        index=False,
    )

    print("\nTUNING RESULTS")
    print(comparison.to_string(index=False))

    eligible = comparison[
        comparison["quality_gate"] == "PASSED"
    ]

    if eligible.empty:
        print("\nNo tuning candidate passed the quality gate.")
        return

    best = eligible.iloc[0]

    print("\nBEST TUNING CANDIDATE")
    print(f"MAE : {best['mae']:,.2f}")
    print(f"RMSE: {best['rmse']:,.2f}")
    print(f"R2  : {best['r2']:.4f}")

    if best["mae"] >= BASELINE_METRICS["mae"]:
        print("\nTUNING DID NOT IMPROVE THE BASELINE.")
        print("No new model version will be registered.")
        return

    model_uri = f"runs:/{best['run_id']}/model"

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
    )

    print("\nMODEL REGISTRATION")
    print(f"Name    : {REGISTERED_MODEL_NAME}")
    print(f"Version : {registered_model.version}")
    print("Status  : Registration completed.")
    print("Champion alias remains unchanged.")


if __name__ == "__main__":
    main()
