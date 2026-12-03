"""Experiment tracking: a JSONL run log (always) plus MLflow runs + model registry (when mlflow is installed)."""

import json
import logging
from pathlib import Path

import pandas as pd

from src import config

logger = logging.getLogger(__name__)


def log_experiment_run(meta: dict, log_path: Path = config.REPORT_DIR / "experiment_runs.jsonl") -> None:
    """Append a structured summary of parameters, metrics, and artifacts to experiment_runs.jsonl."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "training_date": meta.get("training_date"),
        "best_model": meta.get("best_model"),
        "calibration_method": meta.get("calibration_method"),
        "best_params": meta.get("best_params"),
        "threshold_profit": meta.get("threshold_profit"),
        "threshold_f1": meta.get("threshold_f1"),
        "n_train": meta.get("n_train"),
        "n_test": meta.get("n_test"),
        "data_hash": meta.get("data_hash"),
        "test_metrics_at_profit_threshold": meta.get("test_metrics", {}).get("at_profit_threshold", {}),
        "early_session_test_metrics": meta.get("early_session_test_metrics", {}),
        "artifacts": [
            "models/best_model.joblib",
            "models/early_session_model.joblib",
            "models/metadata.json",
            "models/best_params.json",
        ],
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=float) + "\n")
    logger.info("Logged experiment run to %s", log_path)


def log_mlflow_run(meta: dict, comparison: pd.DataFrame, model, input_example: pd.DataFrame) -> None:
    """Log every candidate model's CV/test metrics and the selected model (with signature) to MLflow.

    The selected pipeline is registered as ``config.MLFLOW_REGISTERED_MODEL`` so each retrain creates
    a new version (rollback = load an older version). Skipped with a warning if mlflow is unavailable.
    """
    try:
        import mlflow
        import mlflow.sklearn
        from mlflow.models import infer_signature
    except ImportError:
        logger.warning("mlflow not installed - skipping MLflow tracking (JSONL log still written)")
        return
    try:
        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=f"train-{meta.get('best_model')}"):
            mlflow.set_tags({"stage": "model_selection", "data_hash": meta.get("data_hash", "")})
            for _, row in comparison.iterrows():
                with mlflow.start_run(run_name=str(row["model"]), nested=True):
                    mlflow.log_param("model", row["model"])
                    mlflow.log_metrics({k: float(v) for k, v in row.items() if k != "model" and pd.notna(v)})
            mlflow.log_params(
                {
                    "best_model": meta.get("best_model"),
                    "calibration": meta.get("calibration_method"),
                    "threshold_profit": meta.get("threshold_profit"),
                    **{f"bp_{k}": v for k, v in (meta.get("best_params") or {}).items()},
                }
            )
            mlflow.log_metrics({f"test_{k}": float(v) for k, v in meta["test_metrics"]["at_profit_threshold"].items()})
            mlflow.log_metrics({f"early_{k}": float(v) for k, v in meta.get("early_session_test_metrics", {}).items()})
            ex = input_example.astype({c: "float64" for c in input_example.select_dtypes("integer").columns})
            signature = infer_signature(ex, model.predict_proba(ex))
            mlflow.sklearn.log_model(
                model,
                name="model",
                signature=signature,
                input_example=ex,
                serialization_format="cloudpickle",  # custom CatBoost wrapper + FunctionTransformers
                code_paths=[str(config.ROOT / "src")],
                pyfunc_predict_fn="predict_proba",
                registered_model_name=config.MLFLOW_REGISTERED_MODEL,
            )
            mlflow.log_artifact(str(config.MODEL_DIR / "metadata.json"))
            mlflow.log_artifact(str(config.REPORT_DIR / "model_comparison.csv"))
        logger.info(
            "Logged MLflow run and registered model '%s' (%s)", config.MLFLOW_REGISTERED_MODEL, config.MLFLOW_TRACKING_URI
        )
    except Exception as exc:  # tracking must never break training
        logger.warning("MLflow logging failed: %s", exc)
