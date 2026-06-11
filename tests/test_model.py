"""Model + evaluation tests."""

import pytest

from churn.evaluate import evaluate
from churn.model import MODELS, build_pipeline


@pytest.mark.parametrize("name", MODELS)
def test_pipeline_fits_and_predicts_proba(name, churn_data):
    X, y = churn_data
    pipeline = build_pipeline(name)
    pipeline.fit(X, y)
    proba = pipeline.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_model_has_reasonable_skill(churn_data):
    X, y = churn_data
    pipeline = build_pipeline("gradient_boosting").fit(X, y)
    proba = pipeline.predict_proba(X)[:, 1]
    metrics = evaluate(y, proba)
    # In-sample sanity floor — churn is learnable well above chance.
    assert metrics.roc_auc > 0.75


def test_evaluate_fields(churn_data):
    X, y = churn_data
    pipeline = build_pipeline("logistic_regression").fit(X, y)
    proba = pipeline.predict_proba(X)[:, 1]
    d = evaluate(y, proba).as_dict()
    for key in ("roc_auc", "pr_auc", "f1", "precision", "recall"):
        assert 0.0 <= d[key] <= 1.0
