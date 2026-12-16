
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


STRUCTURAL_MISSING = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "BsmtQual", "BsmtCond", "BsmtFinType1",
]


class HouseDataImputer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        X = X.copy()

        self.lot_frontage_median_ = pd.to_numeric(
            X["LotFrontage"], errors="coerce"
        ).median()

        self.neighborhood_medians_ = (
            X.assign(
                LotFrontage=pd.to_numeric(
                    X["LotFrontage"], errors="coerce"
                )
            )
            .groupby("Neighborhood")["LotFrontage"]
            .median()
            .to_dict()
        )

        self.mas_vnr_area_median_ = pd.to_numeric(
            X["MasVnrArea"], errors="coerce"
        ).median()

        self.garage_yr_blt_median_ = pd.to_numeric(
            X["GarageYrBlt"], errors="coerce"
        ).median()

        return self

    def transform(self, X):
        X = X.copy()

        X["LotFrontage"] = pd.to_numeric(
            X["LotFrontage"], errors="coerce"
        )

        X["MasVnrArea"] = pd.to_numeric(
            X["MasVnrArea"], errors="coerce"
        )

        X["GarageYrBlt"] = pd.to_numeric(
            X["GarageYrBlt"], errors="coerce"
        )

        for col in STRUCTURAL_MISSING:
            X[col] = X[col].fillna("None")

        no_basement = X["TotalBsmtSF"].eq(0)

        for col in ["BsmtExposure", "BsmtFinType2"]:
            X.loc[X[col].isna() & no_basement, col] = "None"
            X[col] = X[col].fillna("Unknown")

        missing_type = X["MasVnrType"].isna()

        X.loc[
            missing_type & X["MasVnrArea"].eq(0),
            "MasVnrType"
        ] = "None"

        X["MasVnrType"] = X["MasVnrType"].fillna("Unknown")
        X["MasVnrArea"] = X["MasVnrArea"].fillna(
            self.mas_vnr_area_median_
        )

        missing_frontage = X["LotFrontage"].isna()

        if missing_frontage.any():
            mapped_frontage = X.loc[
                missing_frontage, "Neighborhood"
            ].map(self.neighborhood_medians_)

            X.loc[missing_frontage, "LotFrontage"] = (
                mapped_frontage.astype("float64")
            )

        X["LotFrontage"] = X["LotFrontage"].fillna(
            self.lot_frontage_median_
        )

        X["GarageYrBlt"] = X["GarageYrBlt"].fillna(
            self.garage_yr_blt_median_
        )

        return X
