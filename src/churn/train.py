"""Train churn models with MLflow experiment tracking, then persist the best.

For each candidate model we log parameters, cross-validated ROC-AUC, and
held-out metrics to MLflow, log the fitted pipeline as an artifact, and finally
select the best model by held-out ROC-AUC and save it for serving.

Usage:
    python -m churn.train                 # compare all models, keep the best
    python -m churn.train --model ridge   # train a single named model
    mlflow ui                             # browse the tracked runs
"""

from __future__ import annotations

import argparse
import json
import os

import joblib
import mlflow
import mlflow.sklearn
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from churn import config
from churn.data import load_churn_data
from churn.evaluate import evaluate
from churn.model import MODELS, build_pipeline


def _setup_mlflow() -> None:
    uri = os.environ.get("MLFLOW_TRACKING_URI", config.MLFLOW_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)


def train(models: tuple[str, ...] = MODELS) -> dict:
    X, y = load_churn_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)

    _setup_mlflow()
    leaderboard = []
    best = {"name": None, "roc_auc": -1.0, "pipeline": None, "metrics": None}

    for name in models:
        with mlflow.start_run(run_name=name):
            pipeline = build_pipeline(name)
            cv_auc = cross_val_score(
                pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
            )
            pipeline.fit(X_train, y_train)
            proba = pipeline.predict_proba(X_test)[:, 1]
            metrics = evaluate(y_test, proba)

            mlflow.log_param("model", name)
            mlflow.log_metric("cv_roc_auc_mean", float(cv_auc.mean()))
            mlflow.log_metric("cv_roc_auc_std", float(cv_auc.std()))
            for key, value in metrics.as_dict().items():
                mlflow.log_metric(f"test_{key}", value)
            mlflow.sklearn.log_model(pipeline, name="model")

            leaderboard.append(
                {"model": name, "cv_roc_auc": float(cv_auc.mean()), **metrics.as_dict()}
            )
            if metrics.roc_auc > best["roc_auc"]:
                best = {
                    "name": name,
                    "roc_auc": metrics.roc_auc,
                    "pipeline": pipeline,
                    "metrics": metrics.as_dict(),
                }

    # Persist the winning model for serving.
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": best["pipeline"], "model_name": best["name"]}, config.MODEL_PATH
    )
    results = {
        "best_model": best["name"],
        "best_metrics": best["metrics"],
        "leaderboard": sorted(leaderboard, key=lambda r: r["roc_auc"], reverse=True),
    }
    config.METRICS_PATH.write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train churn models with MLflow.")
    parser.add_argument(
        "--model", choices=list(MODELS), help="Train only this model (default: all)."
    )
    args = parser.parse_args()
    models = (args.model,) if args.model else MODELS

    results = train(models)
    print("\nLeaderboard (by test ROC-AUC):")
    for row in results["leaderboard"]:
        print(
            f"  {row['model']:<20} ROC-AUC {row['roc_auc']:.3f} | "
            f"PR-AUC {row['pr_auc']:.3f} | F1 {row['f1']:.3f}"
        )
    print(f"\nBest model: {results['best_model']}  ->  {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
