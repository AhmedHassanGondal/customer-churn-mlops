"""Streamlit churn-scoring UI.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from churn import config  # noqa: E402

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="centered")


@st.cache_resource
def load_artifact():
    if not config.MODEL_PATH.exists():
        return None
    return joblib.load(config.MODEL_PATH)


st.title("📉 Customer Churn Prediction")
st.caption("Telco customer-churn scoring. Model selected via an MLflow experiment sweep.")

artifact = load_artifact()
if artifact is None:
    st.warning("No trained model found. Run `python -m churn.train` first.")
    st.stop()

YESNO = ["No", "Yes"]

with st.form("customer"):
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        SeniorCitizen = st.selectbox("Senior citizen", YESNO)
        Partner = st.selectbox("Partner", YESNO)
        Dependents = st.selectbox("Dependents", YESNO)
        tenure = st.number_input("Tenure (months)", 0, 100, 12)
        Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("Paperless billing", YESNO)
        PaymentMethod = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        MonthlyCharges = st.number_input("Monthly charges", 0.0, 200.0, 70.0)
        TotalCharges = st.number_input("Total charges", 0.0, 10000.0, 840.0)
    with col2:
        PhoneService = st.selectbox("Phone service", YESNO)
        MultipleLines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        InternetService = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        OnlineSecurity = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        OnlineBackup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
        DeviceProtection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
        TechSupport = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        StreamingTV = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        StreamingMovies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])

    submitted = st.form_submit_button("Predict churn", use_container_width=True)

if submitted:
    record = {
        "gender": gender, "SeniorCitizen": SeniorCitizen, "Partner": Partner,
        "Dependents": Dependents, "tenure": tenure, "PhoneService": PhoneService,
        "MultipleLines": MultipleLines, "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity, "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection, "TechSupport": TechSupport,
        "StreamingTV": StreamingTV, "StreamingMovies": StreamingMovies,
        "Contract": Contract, "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod, "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges,
    }
    X = pd.DataFrame([record])[config.FEATURE_COLUMNS]
    p = float(artifact["pipeline"].predict_proba(X)[0, 1])
    st.metric("Churn probability", f"{p:.1%}")
    st.progress(min(p, 1.0))
    if p >= 0.5:
        st.error(f"⚠️ Likely to churn (model: {artifact['model_name']})")
    else:
        st.success(f"✅ Likely to stay (model: {artifact['model_name']})")
