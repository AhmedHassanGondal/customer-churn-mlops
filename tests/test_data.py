"""Data-contract tests."""

import pandas as pd

from churn import config


def test_shape_and_columns(churn_data):
    X, y = churn_data
    assert len(X) == 7043
    assert list(X.columns) == config.FEATURE_COLUMNS
    assert X.shape[1] == 19


def test_target_binary_and_rate(churn_data):
    _, y = churn_data
    assert set(y.unique()) <= {0, 1}
    # The Telco dataset has a well-known ~26.5% churn rate.
    assert 0.25 < y.mean() < 0.28


def test_totalcharges_cleaned_to_numeric(churn_data):
    X, _ = churn_data
    assert pd.api.types.is_numeric_dtype(X["TotalCharges"])
    assert not X["TotalCharges"].isna().any()


def test_no_missing_values(churn_data):
    X, y = churn_data
    assert not X.isna().any().any()
    assert not y.isna().any()
