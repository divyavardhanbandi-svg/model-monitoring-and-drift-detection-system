"""
data_generator.py
------------------
Generates two synthetic datasets that simulate a real-world ML monitoring scenario:

1. reference_data.csv -> the data distribution the model was originally TRAINED on.
2. current_data.csv    -> new production data collected LATER, which has intentional
                          drift injected into a couple of features (to simulate real
                          world data drift such as changing customer behavior).

Both datasets share the same schema so they can be fed into the same model.
"""

import numpy as np
import pandas as pd
import os

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def generate_reference_data(n_samples: int = 5000) -> pd.DataFrame:
    """Generates the original training-time data distribution."""
    age = np.random.normal(loc=40, scale=10, size=n_samples).clip(18, 80)
    income = np.random.normal(loc=60000, scale=15000, size=n_samples).clip(15000, 200000)
    credit_score = np.random.normal(loc=680, scale=50, size=n_samples).clip(300, 850)
    tenure_months = np.random.exponential(scale=24, size=n_samples).clip(0, 240)
    num_products = np.random.poisson(lam=2, size=n_samples).clip(0, 8)

    # Target: probability of churn/default, driven by a simple logistic function
    linear_combo = (
        -0.03 * (age - 40)
        - 0.00003 * (income - 60000)
        - 0.02 * (credit_score - 680)
        + 0.01 * tenure_months
        - 0.3 * num_products
    )
    prob = 1 / (1 + np.exp(-linear_combo / 10))
    target = np.random.binomial(1, prob)

    df = pd.DataFrame({
        "age": age,
        "income": income,
        "credit_score": credit_score,
        "tenure_months": tenure_months,
        "num_products": num_products,
        "target": target,
    })
    return df


def generate_current_data(n_samples: int = 2000, inject_drift: bool = True) -> pd.DataFrame:
    """
    Generates newer production data. If inject_drift=True, shifts the distribution
    of 'income' and 'credit_score' to simulate real-world data drift
    (e.g., economic shift, new customer segment, marketing campaign change).
    """
    age = np.random.normal(loc=40, scale=10, size=n_samples).clip(18, 80)

    if inject_drift:
        # Simulate an economic downturn: incomes shift lower, credit scores shift lower
        income = np.random.normal(loc=48000, scale=17000, size=n_samples).clip(10000, 200000)
        credit_score = np.random.normal(loc=630, scale=60, size=n_samples).clip(300, 850)
    else:
        income = np.random.normal(loc=60000, scale=15000, size=n_samples).clip(15000, 200000)
        credit_score = np.random.normal(loc=680, scale=50, size=n_samples).clip(300, 850)

    tenure_months = np.random.exponential(scale=24, size=n_samples).clip(0, 240)
    num_products = np.random.poisson(lam=2, size=n_samples).clip(0, 8)

    linear_combo = (
        -0.03 * (age - 40)
        - 0.00003 * (income - 60000)
        - 0.02 * (credit_score - 680)
        + 0.01 * tenure_months
        - 0.3 * num_products
    )
    prob = 1 / (1 + np.exp(-linear_combo / 10))
    target = np.random.binomial(1, prob)

    df = pd.DataFrame({
        "age": age,
        "income": income,
        "credit_score": credit_score,
        "tenure_months": tenure_months,
        "num_products": num_products,
        "target": target,
    })
    return df


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    reference_df = generate_reference_data()
    current_df = generate_current_data(inject_drift=True)

    reference_df.to_csv(os.path.join(data_dir, "reference_data.csv"), index=False)
    current_df.to_csv(os.path.join(data_dir, "current_data.csv"), index=False)

    print(f"Reference data saved: {reference_df.shape[0]} rows -> {data_dir}/reference_data.csv")
    print(f"Current data saved:   {current_df.shape[0]} rows -> {data_dir}/current_data.csv")


if __name__ == "__main__":
    main()
