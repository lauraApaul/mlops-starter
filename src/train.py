from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

import joblib
import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split

from config import METRICS_PATH, MLFLOW_TRACKING_URI, MODEL_PATH, MODELS_DIR
from data import load_or_create_data
from evaluate import calculate_metrics
from features import TARGET, build_pipeline
from utils import ensure_dir, load_params, save_json


def main() -> None:
    params = load_params()
    random_state = params["random_state"]
    test_size = params["test_size"]
    n_samples = params["n_samples"]
    model_params = params["model"]

    df = load_or_create_data(n_samples=n_samples, random_state=random_state)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = build_pipeline(C=model_params["C"], max_iter=model_params["max_iter"])

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    MLRUNS_DIR = PROJECT_ROOT / "mlruns"

    mlflow.set_tracking_uri(MLRUNS_DIR.resolve().as_uri())
    mlflow.set_experiment("churn-prediction")

    with mlflow.start_run():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        metrics = calculate_metrics(y_test, y_pred, y_prob)

        mlflow.log_params(
            {
                "random_state": random_state,
                "test_size": test_size,
                "n_samples": n_samples,
                **{f"model_{k}": v for k, v in model_params.items()},
            }
        )
        mlflow.log_metrics(metrics)

        ensure_dir(MODELS_DIR)
        joblib.dump(pipeline, MODEL_PATH)
        save_json(metrics, METRICS_PATH)

        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifact(str(METRICS_PATH))

    print("Training complete")
    print(pd.Series(metrics))


if __name__ == "__main__":
    main()
