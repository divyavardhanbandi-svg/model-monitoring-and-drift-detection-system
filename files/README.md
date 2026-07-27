# Model Monitoring & Drift Detection System

A simple, self-contained base project for monitoring an ML model in production:
it detects **data drift** in input features and tracks **model performance
degradation** over time, then produces a report and chart.

## Why this matters
Once a model is deployed, the real world keeps changing (economy, customer
behavior, seasonality, upstream data pipeline changes). If nobody is watching,
model quality silently decays. This project gives you a minimal but complete
pattern for catching that early.

## What it does
1. **Data Drift Detection**
   - **PSI (Population Stability Index)** — the standard metric used in
     finance/credit-risk teams to flag distribution shift per feature.
     - `PSI < 0.1` → stable
     - `0.1–0.2` → moderate drift, monitor
     - `>= 0.2` → significant drift, investigate/retrain
   - **KS Test (Kolmogorov–Smirnov)** — statistical test confirming whether
     two samples come from different distributions (`p < 0.05` = drift).

2. **Model Performance Monitoring**
   - Trains a baseline `RandomForestClassifier` on reference (training-time) data.
   - Evaluates it on both reference and current (production) data using
     accuracy, precision, recall, F1, and ROC-AUC.
   - Flags any metric that drops more than a configurable threshold
     (default 5% relative drop).

3. **Reporting**
   - Console output with a full breakdown.
   - `reports/monitoring_report.txt` — text summary.
   - `reports/drift_report_chart.png` — PSI bar chart, color-coded by severity.

## Project structure
```
model_monitoring_drift_detection/
├── README.md
├── requirements.txt
├── data/                     # generated CSVs (reference + current data)
├── reports/                  # generated report + chart
└── src/
    ├── data_generator.py     # synthetic data with injected drift
    ├── drift_detector.py     # PSI + KS test implementation
    ├── model_monitor.py      # model training + performance comparison
    └── main.py               # orchestrates the full pipeline
```

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python src/main.py
```

This will:
- Generate synthetic `reference_data.csv` (training-time distribution) and
  `current_data.csv` (production data with intentional drift in `income` and
  `credit_score`, simulating something like an economic shift).
- Train a baseline model.
- Run drift detection + performance monitoring.
- Save a report and chart to `reports/`.

## Using your own data
Replace the CSV generation step: put your own `reference_data.csv` and
`current_data.csv` into the `data/` folder (same column schema — numeric
feature columns + a `target` column), and re-run `main.py`. It will detect
the existing files and skip synthetic generation automatically.

## Extending this base project
This is intentionally a simple starting point. Natural next steps:
- Swap the synthetic data generator for a real feature store / warehouse query.
- Add categorical feature drift detection (Chi-squared test or entropy-based PSI).
- Schedule `main.py` as a cron job / Airflow DAG / Cloud Function for
  continuous monitoring.
- Push alerts to Slack/email/PagerDuty when `ACTION NEEDED` is triggered.
- Store historical drift/performance metrics in a database to track trends
  over time instead of a single snapshot comparison.
- Wrap the report in a simple Streamlit or Flask dashboard.
