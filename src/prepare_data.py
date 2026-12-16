
import pandas as pd
import numpy as np
from scipy import sparse

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocessing import HouseDataImputer


# Load dataset
df = pd.read_csv("data/train.csv")

# Separate features and target
X = df.drop(columns=["Id", "SalePrice"])
y = df["SalePrice"]

# Split dataset
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Identify feature types
categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features.append("MSSubClass")
numeric_features.remove("MSSubClass")

# Numeric preprocessing
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(
        strategy="median",
        add_indicator=True
    )),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Complete preprocessing pipeline
full_preprocessor = Pipeline(steps=[
    ("custom_imputer", HouseDataImputer()),
    ("preprocessor", preprocessor)
])

# Fit and transform
X_train_processed = full_preprocessor.fit_transform(X_train)
X_val_processed = full_preprocessor.transform(X_val)

# Validate missing values
def count_missing(data):
    values = data.data if sparse.issparse(data) else np.asarray(data)
    return int(np.isnan(values).sum())

train_missing = count_missing(X_train_processed)
val_missing = count_missing(X_val_processed)

# Display results
print(f"Training original   : {X_train.shape}")
print(f"Validation original : {X_val.shape}")
print(f"Training processed  : {X_train_processed.shape}")
print(f"Validation processed: {X_val_processed.shape}")
print(f"Training missing    : {train_missing}")
print(f"Validation missing  : {val_missing}")

if train_missing > 0 or val_missing > 0:
    raise ValueError("Missing values remain after preprocessing.")

print("\nPreprocessing validation passed.")
