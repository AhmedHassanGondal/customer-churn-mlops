"""Customer Churn Prediction with MLflow experiment tracking.

Public API:
    load_churn_data  -> cleaned (X, y) for the Telco dataset
    build_pipeline   -> sklearn Pipeline (preprocessing + classifier)
    evaluate         -> classification metrics for predicted probabilities
"""

from churn.data import load_churn_data
from churn.model import build_pipeline
from churn.evaluate import evaluate

__all__ = ["load_churn_data", "build_pipeline", "evaluate"]
__version__ = "1.0.0"
