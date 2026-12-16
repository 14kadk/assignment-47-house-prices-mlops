
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)

print(f"Training shape   : {train.shape}")
print(f"Testing shape    : {test.shape}")

print("\nTRAINING DATA TYPES")
print(train.dtypes.value_counts())

print("\nTARGET SUMMARY")
print(train["SalePrice"].describe())

print("\nMISSING VALUES - TRAIN")
missing = train.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

print(missing.to_string())

print("\nMISSING VALUES - TEST")
missing_test = test.isnull().sum()
missing_test = missing_test[missing_test > 0].sort_values(ascending=False)

print(missing_test.to_string())

print("\nDUPLICATE ROWS")
print(f"Train duplicates : {train.duplicated().sum()}")
print(f"Test duplicates  : {test.duplicated().sum()}")

print("\nTARGET VALIDATION")
print(f"Missing SalePrice : {train['SalePrice'].isnull().sum()}")
print(f"SalePrice <= 0    : {(train['SalePrice'] <= 0).sum()}")

print("\nFIRST 5 ROWS")
print(train.head().to_string())
