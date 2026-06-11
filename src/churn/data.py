"""Load and clean the Telco Customer Churn dataset.

The only real data-quality issue is ``TotalCharges``: it is stored as text and
contains 11 blank values (whitespace) for brand-new customers whose ``tenure``
is 0. We coerce it to numeric and fill those with 0 (no charges accrued yet).
"""

from __future__ import annotations

import pandas as pd

from churn import config


def load_churn_data() -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` ready for modelling.

    X : the 19 feature columns (customerID dropped).
    y : 1 = churned (positive class), 0 = retained.
    """
    df = pd.read_csv(config.RAW_DATA_PATH)

    # TotalCharges: blank strings -> NaN -> 0 (these are tenure==0 customers).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # SeniorCitizen ships as 0/1 ints; treat as a category for clean one-hot.
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    y = (df[config.TARGET_COLUMN].str.strip() == "Yes").astype(int)
    X = df[config.FEATURE_COLUMNS].copy()
    return X, y


if __name__ == "__main__":  # pragma: no cover
    X, y = load_churn_data()
    print(f"Loaded {len(X)} rows, {X.shape[1]} features.")
    print(f"Churn rate: {y.mean():.1%}")
    print(X.dtypes)
