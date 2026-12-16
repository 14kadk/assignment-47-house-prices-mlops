
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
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

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features
    )

    model = Pipeline([
        ("custom_imputer", HouseDataImputer()),
        ("preprocessor", preprocessor),
        ("model", HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    residuals = y_val.to_numpy() - predictions
    absolute_errors = np.abs(residuals)

    print("\nRESIDUAL SUMMARY")
    print(f"Mean residual       : {residuals.mean():,.2f}")
    print(f"Median residual     : {np.median(residuals):,.2f}")
    print(f"Mean absolute error : {absolute_errors.mean():,.2f}")
    print(f"90th percentile     : {np.percentile(absolute_errors, 90):,.2f}")
    print(f"95th percentile     : {np.percentile(absolute_errors, 95):,.2f}")
    print(f"Maximum error       : {absolute_errors.max():,.2f}")

    print("\nERROR BY ACTUAL PRICE RANGE")

    error_analysis = pd.DataFrame({
        "ActualPrice": y_val.to_numpy(),
        "AbsoluteError": absolute_errors
    })

    error_analysis["PriceRange"] = pd.qcut(
        error_analysis["ActualPrice"],
        q=5,
        duplicates="drop"
    )

    price_summary = (
        error_analysis.groupby("PriceRange", observed=True)
        .agg(
            Houses=("AbsoluteError", "count"),
            MAE=("AbsoluteError", "mean"),
            MedianError=("AbsoluteError", "median")
        )
        .reset_index()
    )

    print(price_summary.to_string(index=False))

    print("\nTOP 5 LARGEST PREDICTION ERRORS")

    worst_predictions = pd.DataFrame({
        "Id": df.loc[X_val.index, "Id"].to_numpy(),
        "ActualPrice": y_val.to_numpy(),
        "PredictedPrice": predictions,
        "Residual": residuals,
        "AbsoluteError": absolute_errors
    })

    worst_predictions = worst_predictions.nlargest(
        5, "AbsoluteError"
    )

    print(
        worst_predictions.round(2).to_string(index=False)
    )

    output_dir = Path("reports")
    output_dir.mkdir(exist_ok=True)

    validation_results = pd.DataFrame({
        "Id": df.loc[X_val.index, "Id"].to_numpy(),
        "ActualPrice": y_val.to_numpy(),
        "PredictedPrice": predictions,
        "Residual": residuals,
        "AbsoluteError": absolute_errors
    })

    validation_results.to_csv(
        output_dir / "validation_predictions.csv",
        index=False
    )

    print("\nValidation predictions saved to:")
    print("reports/validation_predictions.csv")


if __name__ == "__main__":
    main()
