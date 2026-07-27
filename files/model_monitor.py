"""
model_monitor.py
-----------------
Trains a simple baseline model on the reference data and monitors its
PERFORMANCE (as opposed to data drift) when applied to current production data.

This answers the question: "Even if inputs drifted, did the model's predictive
quality actually degrade?" Both signals (data drift + performance monitoring)
are needed for a complete monitoring system.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

FEATURE_COLUMNS = ["age", "income", "credit_score", "tenure_months", "num_products"]
TARGET_COLUMN = "target"


def train_baseline_model(reference_df: pd.DataFrame) -> RandomForestClassifier:
    """Trains a simple RandomForest classifier on the reference (training-time) data."""
    X = reference_df[FEATURE_COLUMNS]
    y = reference_df[TARGET_COLUMN]

    model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    model.fit(X, y)
    return model


def evaluate_model(model: RandomForestClassifier, df: pd.DataFrame, label: str = "") -> dict:
    """Evaluates the model on a given dataset and returns a metrics dictionary."""
    X = df[FEATURE_COLUMNS]
    y_true = df[TARGET_COLUMN]

    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    metrics = {
        "dataset": label,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
    }
    return metrics


def compare_performance(baseline_metrics: dict, current_metrics: dict,
                         degradation_threshold: float = 0.05) -> dict:
    """
    Compares current performance vs baseline and flags degradation.
    degradation_threshold: relative drop (e.g. 0.05 = 5%) that triggers an alert.
    """
    alerts = {}
    for metric in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
        baseline_val = baseline_metrics[metric]
        current_val = current_metrics[metric]
        drop_pct = (baseline_val - current_val) / (baseline_val + 1e-9)
        alerts[metric] = {
            "baseline": baseline_val,
            "current": current_val,
            "relative_drop_pct": round(drop_pct * 100, 2),
            "degraded": drop_pct > degradation_threshold,
        }
    return alerts
