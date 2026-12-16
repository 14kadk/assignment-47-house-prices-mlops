
import pandas as pd

from config import ID_COLUMN, TARGET_COLUMN, TRAIN_DATA_PATH


def load_training_data(path=TRAIN_DATA_PATH):
    df = pd.read_csv(path)

    validate_training_data(df)

    return df


def validate_training_data(df):
    if df.empty:
        raise ValueError("Dataset is empty.")

    required_columns = {ID_COLUMN, TARGET_COLUMN}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if df[ID_COLUMN].isna().any():
        raise ValueError(f"{ID_COLUMN} contains missing values.")

    if df[ID_COLUMN].duplicated().any():
        raise ValueError(f"{ID_COLUMN} contains duplicate values.")

    if df[TARGET_COLUMN].isna().any():
        raise ValueError(f"{TARGET_COLUMN} contains missing values.")

    if (df[TARGET_COLUMN] <= 0).any():
        raise ValueError(f"{TARGET_COLUMN} must contain positive values.")

    if df.drop(columns=[ID_COLUMN, TARGET_COLUMN]).empty:
        raise ValueError("Dataset has no feature columns.")

    return True
