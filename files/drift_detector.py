"""
drift_detector.py
------------------
Implements two industry-standard statistical methods to detect DATA DRIFT
between a reference (training) dataset and a current (production) dataset:

1. PSI (Population Stability Index) - widely used in finance/credit risk to
   flag when a feature's distribution has shifted.
   Rule of thumb thresholds:
       PSI < 0.1              -> No significant drift
       0.1 <= PSI < 0.2        -> Moderate drift, monitor closely
       PSI >= 0.2              -> Significant drift, investigate / retrain

2. KS Test (Kolmogorov-Smirnov) - a statistical hypothesis test that checks
   whether two samples come from the same distribution.
   If p-value < 0.05 -> distributions are significantly different (drift detected)
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def calculate_psi(reference: pd.Series, current: pd.Series, buckets: int = 10) -> float:
    """Calculates the Population Stability Index for a single numeric feature."""
    reference = reference.dropna().values
    current = current.dropna().values

    # Build bucket edges from the reference distribution's quantiles
    breakpoints = np.quantile(reference, np.linspace(0, 1, buckets + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    breakpoints = np.unique(breakpoints)

    ref_counts, _ = np.histogram(reference, bins=breakpoints)
    cur_counts, _ = np.histogram(current, bins=breakpoints)

    ref_pct = ref_counts / max(len(reference), 1)
    cur_pct = cur_counts / max(len(current), 1)

    # Avoid division by zero / log(0) by flooring at a tiny epsilon
    epsilon = 1e-4
    ref_pct = np.where(ref_pct == 0, epsilon, ref_pct)
    cur_pct = np.where(cur_pct == 0, epsilon, cur_pct)

    psi_values = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    return float(np.sum(psi_values))


def psi_status(psi_value: float) -> str:
    if psi_value < 0.1:
        return "STABLE"
    elif psi_value < 0.2:
        return "MODERATE_DRIFT"
    else:
        return "SIGNIFICANT_DRIFT"


def calculate_ks_test(reference: pd.Series, current: pd.Series) -> tuple:
    """Runs the two-sample KS test. Returns (statistic, p_value)."""
    reference = reference.dropna().values
    current = current.dropna().values
    stat, p_value = ks_2samp(reference, current)
    return float(stat), float(p_value)


def detect_feature_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame,
                          features: list, psi_buckets: int = 10) -> pd.DataFrame:
    """
    Runs PSI + KS test drift detection across a list of numeric features.
    Returns a summary DataFrame with one row per feature.
    """
    rows = []
    for feature in features:
        psi_value = calculate_psi(reference_df[feature], current_df[feature], buckets=psi_buckets)
        ks_stat, ks_p_value = calculate_ks_test(reference_df[feature], current_df[feature])

        rows.append({
            "feature": feature,
            "psi": round(psi_value, 4),
            "psi_status": psi_status(psi_value),
            "ks_statistic": round(ks_stat, 4),
            "ks_p_value": round(ks_p_value, 6),
            "ks_drift_detected": ks_p_value < 0.05,
            "reference_mean": round(reference_df[feature].mean(), 2),
            "current_mean": round(current_df[feature].mean(), 2),
            "mean_shift_pct": round(
                100 * (current_df[feature].mean() - reference_df[feature].mean())
                / (abs(reference_df[feature].mean()) + 1e-9), 2
            ),
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Quick smoke test with synthetic data
    ref = pd.Series(np.random.normal(0, 1, 1000))
    cur = pd.Series(np.random.normal(0.5, 1.2, 1000))  # shifted distribution
    print("PSI:", calculate_psi(ref, cur))
    print("KS test:", calculate_ks_test(ref, cur))
