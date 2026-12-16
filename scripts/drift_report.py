
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "train.csv"
REPORT_DIR = ROOT_DIR / "reports"

RANDOM_STATE = 42
REFERENCE_SIZE = 0.7
PSI_EPSILON = 1e-6
SIGNIFICANCE_LEVEL = 0.05

NUMERIC_FEATURES = [
    "OverallQual",
    "GrLivArea",
    "TotalBsmtSF",
    "GarageArea",
    "YearBuilt",
]

CATEGORICAL_FEATURES = [
    "Neighborhood",
    "HouseStyle",
]

PSI_THRESHOLDS = {
    "low": 0.1,
    "moderate": 0.2,
}


def calculate_numeric_psi(reference, current):
    quantiles = np.linspace(0, 1, 11)
    edges = np.unique(np.quantile(reference, quantiles))

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_bins = pd.cut(reference, bins=edges)
    current_bins = pd.cut(current, bins=edges)

    reference_counts = (
        reference_bins.value_counts(sort=False).to_numpy()
    )
    current_counts = (
        current_bins.value_counts(sort=False).to_numpy()
    )

    reference_pct = np.clip(
        reference_counts / len(reference),
        PSI_EPSILON,
        None,
    )
    current_pct = np.clip(
        current_counts / len(current),
        PSI_EPSILON,
        None,
    )

    return float(
        np.sum(
            (current_pct - reference_pct)
            * np.log(current_pct / reference_pct)
        )
    )


def calculate_categorical_psi(reference, current):
    categories = sorted(
        set(reference.unique()) | set(current.unique())
    )

    reference_counts = (
        reference.value_counts()
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    current_counts = (
        current.value_counts()
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    reference_pct = np.clip(
        reference_counts / len(reference),
        PSI_EPSILON,
        None,
    )
    current_pct = np.clip(
        current_counts / len(current),
        PSI_EPSILON,
        None,
    )

    return float(
        np.sum(
            (current_pct - reference_pct)
            * np.log(current_pct / reference_pct)
        )
    )


def categorical_chi_square(reference, current):
    combined_counts = pd.concat(
        [reference, current]
    ).value_counts()

    rare_categories = combined_counts[
        combined_counts < 5
    ].index

    reference_grouped = reference.where(
        ~reference.isin(rare_categories),
        "__OTHER__",
    )

    current_grouped = current.where(
        ~current.isin(rare_categories),
        "__OTHER__",
    )

    categories = sorted(
        set(reference_grouped.unique())
        | set(current_grouped.unique())
    )

    if len(categories) < 2:
        return 1.0

    contingency = np.array([
        reference_grouped.value_counts()
        .reindex(categories, fill_value=0)
        .to_numpy(),

        current_grouped.value_counts()
        .reindex(categories, fill_value=0)
        .to_numpy(),
    ])

    _, p_value, _, _ = chi2_contingency(contingency)

    return float(p_value)


def simulate_drift(data):
    drifted = data.copy()
    rng = np.random.default_rng(RANDOM_STATE)

    drifted["GrLivArea"] = (
        drifted["GrLivArea"] * 1.25
    ).round()

    drifted["GarageArea"] = (
        drifted["GarageArea"] * 1.20
    ).round()

    drifted["YearBuilt"] = (
        drifted["YearBuilt"] + 10
    ).clip(upper=2010)

    drifted["OverallQual"] = (
        drifted["OverallQual"] + 1
    ).clip(upper=10)

    neighborhood_mask = rng.random(len(drifted)) < 0.35
    drifted.loc[
        neighborhood_mask,
        "Neighborhood",
    ] = "NridgHt"

    style_mask = rng.random(len(drifted)) < 0.35
    drifted.loc[
        style_mask,
        "HouseStyle",
    ] = "1Story"

    return drifted


def interpret_psi(psi):
    if psi < PSI_THRESHOLDS["low"]:
        return "Low"

    if psi < PSI_THRESHOLDS["moderate"]:
        return "Moderate"

    return "High"


def analyze_feature(feature, feature_type, reference, current):
    if feature_type == "numeric":
        psi = calculate_numeric_psi(reference, current)
        _, p_value = ks_2samp(reference, current)
        test_name = "KS test"

    else:
        psi = calculate_categorical_psi(reference, current)
        p_value = categorical_chi_square(reference, current)
        test_name = "Chi-square test"

    return {
        "feature": feature,
        "feature_type": feature_type,
        "psi": round(psi, 6),
        "psi_status": interpret_psi(psi),
        "statistical_test": test_name,
        "p_value": p_value,
    }


def apply_bonferroni_correction(report, features):
    report["p_value_adjusted"] = np.nan

    for scenario in ["normal", "drift"]:
        mask = report["scenario"] == scenario

        adjusted = (
            report.loc[mask, "p_value"] * len(features)
        ).clip(upper=1.0)

        report.loc[mask, "p_value_adjusted"] = adjusted

    report["statistically_significant"] = (
        report["p_value_adjusted"] < SIGNIFICANCE_LEVEL
    )

    return report


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    missing = set(features) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing features: {sorted(missing)}"
        )

    data = data[features].dropna().reset_index(drop=True)

    if len(data) < 100:
        raise ValueError(
            "Insufficient data for drift analysis."
        )

    shuffled = data.sample(
        frac=1,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    split_index = int(len(shuffled) * REFERENCE_SIZE)

    reference = shuffled.iloc[:split_index].copy()
    normal = shuffled.iloc[split_index:].copy()
    drifted = simulate_drift(normal)

    results = []

    for feature in NUMERIC_FEATURES:
        for scenario, current in [
            ("normal", normal),
            ("drift", drifted),
        ]:
            result = analyze_feature(
                feature,
                "numeric",
                reference[feature],
                current[feature],
            )
            result["scenario"] = scenario
            results.append(result)

    for feature in CATEGORICAL_FEATURES:
        for scenario, current in [
            ("normal", normal),
            ("drift", drifted),
        ]:
            result = analyze_feature(
                feature,
                "categorical",
                reference[feature],
                current[feature],
            )
            result["scenario"] = scenario
            results.append(result)

    report = pd.DataFrame(results)

    report = apply_bonferroni_correction(
        report,
        features,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = REPORT_DIR / "drift_report.csv"
    json_path = REPORT_DIR / "drift_summary.json"

    report.to_csv(csv_path, index=False)

    summary = {
        "dataset": DATA_PATH.name,
        "random_state": RANDOM_STATE,
        "reference_rows": len(reference),
        "normal_rows": len(normal),
        "drift_rows": len(drifted),
        "features_analyzed": len(features),
        "psi_thresholds": PSI_THRESHOLDS,
        "significance_level": SIGNIFICANCE_LEVEL,
        "multiple_testing_correction": "Bonferroni",
        "normal_high_psi": int(
            (
                (report["scenario"] == "normal")
                & (report["psi_status"] == "High")
            ).sum()
        ),
        "drift_high_psi": int(
            (
                (report["scenario"] == "drift")
                & (report["psi_status"] == "High")
            ).sum()
        ),
        "normal_significant_tests": int(
            (
                (report["scenario"] == "normal")
                & report["statistically_significant"]
            ).sum()
        ),
        "drift_significant_tests": int(
            (
                (report["scenario"] == "drift")
                & report["statistically_significant"]
            ).sum()
        ),
        "note": (
            "Drift scenario is simulated for testing. "
            "It does not represent observed production drift."
        ),
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nDRIFT ANALYSIS COMPLETED")
    print("=" * 65)

    print(
        report[
            [
                "scenario",
                "feature",
                "psi",
                "psi_status",
                "statistical_test",
                "p_value",
                "p_value_adjusted",
                "statistically_significant",
            ]
        ].to_string(index=False)
    )

    print("\nSUMMARY")
    print(json.dumps(summary, indent=4))

    print("\nReports saved:")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
