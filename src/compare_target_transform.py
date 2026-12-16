
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocessing import HouseDataImputer


def build_preprocessor(numeric_features, categorical_features):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="median",
            add_indicator=True
        )),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features)
        ],
        sparse_threshold=0.0
    )


def build_model(numeric_features, categorical_features):
    return Pipeline([
        ("custom_imputer", HouseDataImputer()),
        ("preprocessor", build_preprocessor(
            numeric_features,
            categorical_features
        )),
        ("model", HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42
        ))
    ])


def evaluate_model(name, y_true, predictions):
    return {
        "Model": name,
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "R2": r2_score(y_true, predictions)
    }


def main():
    df = pd.read_csv("data/train.csv")

    X = df.drop(columns=["Id", "SalePrice"])
    y = df["SalePrice"]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    numeric_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    categorical_features.append("MSSubClass")
    numeric_features.remove("MSSubClass")

    results = []

    # Baseline: original target
    baseline_model = build_model(
        numeric_features,
        categorical_features
    )

    baseline_model.fit(X_train, y_train)
    baseline_predictions = baseline_model.predict(X_val)

    results.append(
        evaluate_model(
            "Original Target",
            y_val,
            baseline_predictions
        )
    )

    # Experiment: log-transformed target
    log_model = build_model(
        numeric_features,
        categorical_features
    )

    log_model.fit(X_train, np.log1p(y_train))
    log_predictions = np.expm1(log_model.predict(X_val))

    results.append(
        evaluate_model(
            "Log Transformed Target",
            y_val,
            log_predictions
        )
    )

    comparison = pd.DataFrame(results)

    print("\nTARGET TRANSFORMATION COMPARISON")
    print(
        comparison.to_string(
            index=False,
            formatters={
                "MAE": "{:,.2f}".format,
                "RMSE": "{:,.2f}".format,
                "R2": "{:.4f}".format
            }
        )
    )

    print("\nMETRIC IMPROVEMENT")

    baseline = comparison.iloc[0]
    transformed = comparison.iloc[1]

    for metric in ["MAE", "RMSE"]:
        improvement = (
            (baseline[metric] - transformed[metric])
            / baseline[metric]
        ) * 100

        print(f"{metric} improvement: {improvement:+.2f}%")

    r2_change = transformed["R2"] - baseline["R2"]
    print(f"R2 change: {r2_change:+.4f}")


if __name__ == "__main__":
    main()
