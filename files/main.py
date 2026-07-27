"""
main.py
-------
Entry point for the Model Monitoring & Drift Detection System.

Pipeline:
1. Generate (or load) reference data and current production data.
2. Train a baseline model on reference data.
3. Run DATA DRIFT detection (PSI + KS test) on all input features.
4. Run MODEL PERFORMANCE monitoring (accuracy, precision, recall, F1, ROC-AUC).
5. Print a console report and save a visual PNG chart + a text report to /reports.

Run with:
    python src/main.py
"""

import os
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless rendering, no display needed
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_generator import generate_reference_data, generate_current_data
from drift_detector import detect_feature_drift
from model_monitor import (
    train_baseline_model, evaluate_model, compare_performance, FEATURE_COLUMNS
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")


def load_or_generate_data():
    """Loads CSVs from /data if present, otherwise generates fresh synthetic data."""
    ref_path = os.path.join(DATA_DIR, "reference_data.csv")
    cur_path = os.path.join(DATA_DIR, "current_data.csv")

    if os.path.exists(ref_path) and os.path.exists(cur_path):
        reference_df = pd.read_csv(ref_path)
        current_df = pd.read_csv(cur_path)
    else:
        os.makedirs(DATA_DIR, exist_ok=True)
        reference_df = generate_reference_data()
        current_df = generate_current_data(inject_drift=True)
        reference_df.to_csv(ref_path, index=False)
        current_df.to_csv(cur_path, index=False)

    return reference_df, current_df


def print_section(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def build_drift_chart(drift_report: pd.DataFrame, save_path: str):
    """Creates a simple bar chart of PSI values per feature, color-coded by severity."""
    color_map = {"STABLE": "#4CAF50", "MODERATE_DRIFT": "#FFC107", "SIGNIFICANT_DRIFT": "#F44336"}
    colors = [color_map[status] for status in drift_report["psi_status"]]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(drift_report["feature"], drift_report["psi"], color=colors)
    plt.axhline(0.1, color="orange", linestyle="--", linewidth=1, label="Moderate drift threshold (0.1)")
    plt.axhline(0.2, color="red", linestyle="--", linewidth=1, label="Significant drift threshold (0.2)")
    plt.ylabel("PSI (Population Stability Index)")
    plt.title("Feature Drift Report (PSI per Feature)")
    plt.legend()
    plt.xticks(rotation=20)
    plt.tight_layout()

    for bar, value in zip(bars, drift_report["psi"]):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.005, str(value),
                  ha="center", va="bottom", fontsize=9)

    plt.savefig(save_path, dpi=150)
    plt.close()


def write_text_report(drift_report: pd.DataFrame, baseline_metrics: dict,
                       current_metrics: dict, performance_alerts: dict, save_path: str):
    lines = []
    lines.append("MODEL MONITORING & DRIFT DETECTION REPORT")
    lines.append("=" * 50)

    lines.append("\n--- 1. DATA DRIFT SUMMARY (PSI + KS Test) ---")
    lines.append(drift_report.to_string(index=False))

    drifted_features = drift_report[drift_report["psi_status"] != "STABLE"]["feature"].tolist()
    if drifted_features:
        lines.append(f"\n[ALERT] Drift detected in features: {', '.join(drifted_features)}")
    else:
        lines.append("\n[OK] No significant data drift detected in any feature.")

    lines.append("\n--- 2. MODEL PERFORMANCE: BASELINE (Reference Data) ---")
    for k, v in baseline_metrics.items():
        lines.append(f"  {k}: {v}")

    lines.append("\n--- 3. MODEL PERFORMANCE: CURRENT (Production Data) ---")
    for k, v in current_metrics.items():
        lines.append(f"  {k}: {v}")

    lines.append("\n--- 4. PERFORMANCE DEGRADATION ALERTS ---")
    any_degraded = False
    for metric, result in performance_alerts.items():
        flag = "DEGRADED" if result["degraded"] else "OK"
        if result["degraded"]:
            any_degraded = True
        lines.append(
            f"  {metric:10s}: baseline={result['baseline']:.4f}  current={result['current']:.4f}  "
            f"drop={result['relative_drop_pct']}%  [{flag}]"
        )

    lines.append("\n--- 5. OVERALL SYSTEM VERDICT ---")
    if drifted_features or any_degraded:
        lines.append("  STATUS: ACTION NEEDED -> Investigate drifted features and/or retrain the model.")
    else:
        lines.append("  STATUS: HEALTHY -> No action needed at this time.")

    report_text = "\n".join(lines)
    with open(save_path, "w") as f:
        f.write(report_text)

    return report_text


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    print_section("STEP 1: Loading / Generating Data")
    reference_df, current_df = load_or_generate_data()
    print(f"Reference data: {reference_df.shape[0]} rows")
    print(f"Current data:   {current_df.shape[0]} rows")

    print_section("STEP 2: Training Baseline Model")
    model = train_baseline_model(reference_df)
    print("Baseline RandomForestClassifier trained on reference data.")

    print_section("STEP 3: Data Drift Detection (PSI + KS Test)")
    drift_report = detect_feature_drift(reference_df, current_df, FEATURE_COLUMNS)
    print(drift_report.to_string(index=False))

    print_section("STEP 4: Model Performance Monitoring")
    baseline_metrics = evaluate_model(model, reference_df, label="reference")
    current_metrics = evaluate_model(model, current_df, label="current")
    print("Baseline metrics:", baseline_metrics)
    print("Current metrics: ", current_metrics)

    performance_alerts = compare_performance(baseline_metrics, current_metrics)

    print_section("STEP 5: Generating Report + Chart")
    chart_path = os.path.join(REPORTS_DIR, "drift_report_chart.png")
    build_drift_chart(drift_report, chart_path)
    print(f"Chart saved to: {chart_path}")

    text_report_path = os.path.join(REPORTS_DIR, "monitoring_report.txt")
    report_text = write_text_report(
        drift_report, baseline_metrics, current_metrics, performance_alerts, text_report_path
    )
    print(f"Text report saved to: {text_report_path}")

    print_section("FINAL REPORT")
    print(report_text)


if __name__ == "__main__":
    main()
