# 📉 Customer Churn Prediction + MLOps

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

End-to-end **customer-churn prediction** on the classic IBM **Telco** dataset,
built the way an ML team actually ships a model — with **experiment tracking,
model comparison & selection, a serving API, tests, CI and Docker**.

What makes it an *MLOps* project, not just a notebook:

- 🧪 **MLflow experiment tracking** — every candidate model logs its params,
  cross-validated and held-out metrics, and the fitted pipeline as an artifact
  to a SQLite-backed tracking store. `mlflow ui` gives you the full leaderboard.
- 🏆 **Automated model selection** — three models are swept and the best by
  held-out ROC-AUC is promoted and persisted for serving.
- 🔁 **Reproducible** — one command (or `make train`) cleans the data, runs the
  sweep, and writes the model + metrics. `pytest` + CI guard it.
- 🚀 **Served** — typed **FastAPI** `/predict` endpoint and a **Streamlit** UI.
- 🐳 **Containerised** — `Dockerfile` trains at build and serves with uvicorn.

---

## 📊 Results

5-fold CV + 20% held-out test (churn base rate ≈ 26.5%):

| Model | CV ROC-AUC | Test ROC-AUC | PR-AUC | F1 |
| ----- | ---------- | ------------ | ------ | -- |
| **Gradient Boosting** ⭐ | 0.848 | **0.843** | 0.660 | 0.581 |
| Logistic Regression | 0.846 | 0.842 | 0.633 | 0.614 |
| Random Forest | 0.841 | 0.839 | 0.645 | 0.615 |

⭐ Gradient Boosting is auto-selected as the best model by test ROC-AUC and saved
to `models/churn_model.joblib`. (The linear model trades precision for the
highest recall — useful if the business cares most about catching churners.)

---

## 🗂️ Project structure

```
customer-churn-mlops/
├── data/
│   ├── telco_churn.csv        # IBM Telco Customer Churn (committed)
│   └── README.md
├── src/churn/
│   ├── config.py              # schema + MLflow settings
│   ├── data.py                # load + clean (TotalCharges blanks -> numeric)
│   ├── features.py            # ColumnTransformer (scale + one-hot)
│   ├── model.py               # pipeline factory (LR / RF / GBM)
│   ├── evaluate.py            # ROC-AUC / PR-AUC / F1 / precision / recall
│   ├── train.py               # MLflow sweep + select best + persist
│   └── api.py                 # FastAPI scoring service
├── app/streamlit_app.py       # interactive churn scorer
├── tests/                     # data / model / API tests
├── Makefile                   # install / train / test / serve / mlflow
├── ci.example.yml             # GitHub Actions CI
├── Dockerfile
├── pyproject.toml
└── requirements.txt
```

---

## 🚀 Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .   # or: make install

# Sweep models, track in MLflow, persist the best
python -m churn.train                                  # or: make train

# Browse the experiment runs
mlflow ui --backend-store-uri sqlite:///mlflow.db      # or: make mlflow

# Test
pytest                                                 # or: make test

# Serve the API ...
uvicorn churn.api:app --reload                         # http://127.0.0.1:8000/docs
# ... or the dashboard
streamlit run app/streamlit_app.py
```

### Score a customer

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure": 1, "Contract": "Month-to-month", "InternetService": "Fiber optic",
       "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0, "TotalCharges": 95.0,
       "OnlineSecurity": "No", "TechSupport": "No"}'
```

```json
{ "churn_probability": 0.78, "churn": true, "risk_band": "high", "model_name": "gradient_boosting" }
```

### Docker

```bash
docker build -t churn .
docker run -p 8000:8000 churn      # model trained at build time
```

---

## 🧠 Design notes

- **Honest data cleaning** — `TotalCharges` ships as text with 11 blank values
  for tenure-0 customers; we coerce to numeric and fill with 0.
- **Imbalance-aware** — `class_weight="balanced"` for the linear/forest models;
  metrics emphasise ROC-AUC / PR-AUC over raw accuracy given the ~27% base rate.
- **Leakage-free** — preprocessing lives inside the `Pipeline`, so scaling and
  encoding are fit on training folds only during cross-validation.
- **Swap the tracking store** — set `MLFLOW_TRACKING_URI` to point at a remote
  MLflow server instead of the bundled SQLite store.

---

## ⚙️ Enabling CI

The workflow is provided as `ci.example.yml`. Activate it with:

```bash
mkdir -p .github/workflows && git mv ci.example.yml .github/workflows/ci.yml
git commit -m "ci: enable GitHub Actions" && git push
```

---

## 🎯 What this project demonstrates

The full ML lifecycle: data cleaning → an sklearn `Pipeline` → **tracked,
comparable experiments** → **automated model selection** → a **served, tested,
containerised** model. This is the MLOps loop teams expect a data scientist /
ML engineer to own.

## 📚 Data & license

Dataset: IBM **Telco Customer Churn** (7,043 customers, 19 features). See
[`data/README.md`](data/README.md). Code under the MIT License
([`LICENSE`](LICENSE)).
