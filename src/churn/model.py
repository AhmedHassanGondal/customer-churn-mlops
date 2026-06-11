"""Model factory: preprocessing + classifier as one sklearn Pipeline."""

from __future__ import annotations

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from churn import config
from churn.features import build_preprocessor

# The classes are imbalanced (~27% churn); balance them for the linear/forest models.
MODELS = ("logistic_regression", "random_forest", "gradient_boosting")


def _make_classifier(name: str):
    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        )
    if name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=config.RANDOM_STATE)
    raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(MODELS)}")


def build_pipeline(model_name: str = "gradient_boosting") -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", _make_classifier(model_name)),
        ]
    )
