"""Scoring helper shared by the dashboard and FastAPI backend."""

from typing import Dict

import pandas as pd

from src import config
from src.explain import (
    HAS_SHAP,
    _transform_df,
    counterfactual_local,
    load_artifacts,
    make_shap_fn,
    occlusion_local,
    shap_local,
)


class PurchaseIntentModel:
    def __init__(self) -> None:
        self.pipe, self.meta = load_artifacts()
        self.threshold: float = float(self.meta["threshold_profit"])
        self._shap_fn = None
        bg_path = config.REPORT_DIR / "background_sample.csv"
        if HAS_SHAP and bg_path.exists():
            bg = pd.read_csv(bg_path)
            self._shap_fn = make_shap_fn(self.pipe, _transform_df(self.pipe, bg)[0])

    def predict(self, session: Dict, threshold: float = None, top_k: int = 8) -> dict:
        row = pd.DataFrame([session])[config.RAW_FEATURE_COLS]
        proba = float(self.pipe.predict_proba(row)[0, 1])
        th = self.threshold if threshold is None else float(threshold)
        if self._shap_fn is not None:
            contrib, method = shap_local(self.pipe, self._shap_fn, row, top_k), "SHAP"
        else:
            contrib, method = occlusion_local(self.pipe, row, self.meta["baseline_session"], top_k), "What-if (occlusion)"
        margin = abs(proba - th)
        conf = "high" if margin > 0.25 else "medium" if margin > 0.10 else "low"
        return {
            "probability": proba,
            "will_buy": proba >= th,
            "threshold": th,
            "confidence": conf,
            "explanation_method": method,
            "contributions": contrib,
        }

    def predict_batch(self, df: pd.DataFrame, threshold: float = None) -> pd.DataFrame:
        th = self.threshold if threshold is None else float(threshold)
        X = df[config.RAW_FEATURE_COLS].copy()
        probs = self.pipe.predict_proba(X)[:, 1]
        out = df.copy()
        out["probability"] = probs
        out["will_buy"] = probs >= th
        return out

    def counterfactual(self, session: Dict, threshold: float = None) -> dict:
        th = self.threshold if threshold is None else float(threshold)
        row = pd.DataFrame([session])[config.RAW_FEATURE_COLS]
        return counterfactual_local(self.pipe, row, th)
