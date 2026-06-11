"""FastAPI service exposing the churn model.

Endpoints
---------
GET  /health     liveness + whether a model is loaded
POST /predict    score a single customer's churn risk
GET  /           redirects to Swagger docs

Run:
    uvicorn churn.api:app --reload
"""

from __future__ import annotations

from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from churn import config

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Telco customer-churn scoring backed by an MLflow-tracked model.",
    version="1.0.0",
)

_ARTIFACT: Optional[dict] = None


def _get_artifact() -> dict:
    global _ARTIFACT
    if _ARTIFACT is None:
        if not config.MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model not found. Run `python -m churn.train`.",
            )
        _ARTIFACT = joblib.load(config.MODEL_PATH)
    return _ARTIFACT


class Customer(BaseModel):
    """One customer. Defaults describe a typical month-to-month subscriber."""

    gender: str = Field("Female", examples=["Male"])
    SeniorCitizen: str = Field("No", examples=["Yes"])
    Partner: str = Field("Yes", examples=["No"])
    Dependents: str = Field("No", examples=["Yes"])
    tenure: int = Field(12, ge=0, examples=[1])
    PhoneService: str = Field("Yes", examples=["No"])
    MultipleLines: str = Field("No", examples=["No phone service"])
    InternetService: str = Field("Fiber optic", examples=["DSL"])
    OnlineSecurity: str = Field("No", examples=["Yes"])
    OnlineBackup: str = Field("No", examples=["Yes"])
    DeviceProtection: str = Field("No", examples=["Yes"])
    TechSupport: str = Field("No", examples=["Yes"])
    StreamingTV: str = Field("No", examples=["Yes"])
    StreamingMovies: str = Field("No", examples=["Yes"])
    Contract: str = Field("Month-to-month", examples=["Two year"])
    PaperlessBilling: str = Field("Yes", examples=["No"])
    PaymentMethod: str = Field("Electronic check", examples=["Mailed check"])
    MonthlyCharges: float = Field(70.0, ge=0, examples=[89.1])
    TotalCharges: float = Field(840.0, ge=0, examples=[1889.5])


class ChurnResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    churn_probability: float
    churn: bool
    risk_band: str
    model_name: str


def _risk_band(p: float) -> str:
    if p < 0.3:
        return "low"
    if p < 0.6:
        return "medium"
    return "high"


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": config.MODEL_PATH.exists()}


@app.post("/predict", response_model=ChurnResponse)
def predict(customer: Customer) -> ChurnResponse:
    artifact = _get_artifact()
    pipeline = artifact["pipeline"]
    X = pd.DataFrame([customer.model_dump()])[config.FEATURE_COLUMNS]
    probability = float(pipeline.predict_proba(X)[0, 1])
    return ChurnResponse(
        churn_probability=round(probability, 4),
        churn=probability >= 0.5,
        risk_band=_risk_band(probability),
        model_name=artifact.get("model_name", "unknown"),
    )
