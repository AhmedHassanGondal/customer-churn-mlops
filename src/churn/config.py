"""Central configuration: paths, dataset schema, MLflow settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "telco_churn.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# MLflow tracking. A local SQLite backend is the recommended store (the bare
# filesystem store is deprecated in recent MLflow). Override with the
# MLFLOW_TRACKING_URI environment variable to point at a remote server.
MLFLOW_EXPERIMENT = "telco-churn"
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

RANDOM_STATE = 42

# --------------------------------------------------------------------------- #
# Schema (IBM Telco Customer Churn dataset)
# --------------------------------------------------------------------------- #
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"          # Yes / No  ->  1 / 0 (positive class = churned)

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
