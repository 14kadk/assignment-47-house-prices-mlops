
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from config import (
    QUALITY_GATE,
    RANDOM_STATE,
    VALIDATION_SIZE,
)
from data import load_training_data
from mlflow.models import infer_signature
from preprocessing import HouseDataImputer
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


EXPERIMENT_NAME = "House Prices Prediction"
REGISTERED_MODEL_NAME = "HousePricePredictor"
TRACKING_URI = "sqlite:///mlflow.db"

TRUSTED_TYPES = [
    "preprocessing.HouseDataImputer",
    "numpy.dtype",
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


def build_preprocessor(numeric_features, categorical_features):
    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
            ),
        ),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore"),
        ),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        sparse_threshold=0.0,
    )


def build_pipeline(model, numeric_features, categorical_features):
    return Pipeline([
        ("custom_imputer", HouseDataImputer()),
        (
            "preprocessor",
            build_preprocessor(
                numeric_features,
                categorical_features,
            ),
        ),
        ("model", model),
    ])


def evaluate_model(y_true, predictions):
    return {
        "mae": mean_absolute_error(y_true, predictions),
        "rmse": np.sqrt(
            mean_squared_error(y_true, predictions)
        ),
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

    hgb_params = {
        "max_iter": 300,
        "learning_rate": 0.05,
        "max_leaf_nodes": 15,
        "l2_regularization": 1.0,
        "random_state": RANDOM_STATE,
    }

    candidates = {
        "Ridge": build_pipeline(
            Ridge(alpha=10.0),
            numeric_features,
            categorical_features,
        ),

        "Random Forest": build_pipeline(
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            numeric_features,
            categorical_features,
        ),

        "HistGradientBoosting Original": build_pipeline(
            HistGradientBoostingRegressor(**hgb_params),
            numeric_features,
            categorical_features,
        ),

        "HistGradientBoosting Log Target": TransformedTargetRegressor(
            regressor=build_pipeline(
                HistGradientBoostingRegressor(**hgb_params),
                numeric_features,
                categorical_features,
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
    }

    results = []

    for name, model in candidates.items():
        print(f"\nTraining {name}...")

        with mlflow.start_run(run_name=name) as run:
            model.fit(X_train, y_train)

            predictions = model.predict(X_val)
            metrics = evaluate_model(y_val, predictions)
            passed = check_quality_gate(metrics)

            mlflow.log_params({
                "model_name": name,
                "validation_size": len(X_val),
                "validation_fraction": VALIDATION_SIZE,
                "random_state": RANDOM_STATE,
                "target_transformation": (
                    "log1p" if "Log Target" in name else "none"
                ),
            })

            if name == "Ridge":
                mlflow.log_param("alpha", 10.0)

            elif name == "Random Forest":
                mlflow.log_params({
                    "n_estimators": 300,
                    "min_samples_leaf": 2,
                })

            else:
                mlflow.log_params(hgb_params)

            mlflow.log_metrics(metrics)

            mlflow.set_tags({
                "quality_gate": "PASSED" if passed else "FAILED",
                "algorithm": name.split()[0],
                "dataset": "House Prices",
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
                "model": name,
                "run_id": run.info.run_id,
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
        "mae"
    ).reset_index(drop=True)

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    comparison.to_csv(
        reports_dir / "mlflow_model_comparison.csv",
        index=False,
    )

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    eligible_models = comparison[
        comparison["quality_gate"] == "PASSED"
    ]

    if eligible_models.empty:
        print("\nQUALITY GATE FAILED")
        print("No model is eligible for registration.")
        return

    best_model = eligible_models.iloc[0]

    print("\nSELECTED MODEL")
    print(f"Name: {best_model['model']}")
    print(f"MAE : {best_model['mae']:,.2f}")
    print(f"RMSE: {best_model['rmse']:,.2f}")
    print(f"R2  : {best_model['r2']:.4f}")

    model_uri = f"runs:/{best_model['run_id']}/model"

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
    )

    print("\nMODEL REGISTRATION")
    print(f"Name    : {REGISTERED_MODEL_NAME}")
    print(f"Version : {registered_model.version}")
    print("Status  : Registration completed.")


if __name__ == "__main__":
    main()
