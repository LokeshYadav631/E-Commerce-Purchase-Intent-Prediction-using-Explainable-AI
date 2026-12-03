"""Lightweight file-based JSONL experiment tracking for pipeline runs."""
import json
import logging
from pathlib import Path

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
