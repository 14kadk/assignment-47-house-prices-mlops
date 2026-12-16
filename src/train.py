
import numpy as np
import pandas as pd

from config import RANDOM_STATE, VALIDATION_SIZE
from data import load_training_data
from preprocessing import HouseDataImputer
from sklearn.compose import ColumnTransformer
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
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(
            mean_squared_error(y_true, predictions)
        ),
        "R2": r2_score(y_true, predictions),
    }


def main():
    df = load_training_data()

    X = df.drop(columns=["Id", "SalePrice"])
    y = df["SalePrice"]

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

    candidates = {
        "Ridge": Ridge(alpha=10.0),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }

    results = []

    for name, model in candidates.items():
        pipeline = build_pipeline(
            model,
            numeric_features,
            categorical_features,
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_val)
        metrics = evaluate_model(y_val, predictions)

        results.append({
            "Model": name,
            **metrics,
        })

        print(
            f"{name} | "
            f"MAE: {metrics['MAE']:,.2f} | "
            f"RMSE: {metrics['RMSE']:,.2f} | "
            f"R2: {metrics['R2']:.4f}"
        )

    comparison = pd.DataFrame(results).sort_values(
        "MAE"
    ).reset_index(drop=True)

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
