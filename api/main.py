"""FastAPI inference & explanation service for E-Commerce Purchase Intent Prediction."""
from functools import lru_cache
from typing import Any, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import config
from src.predict import PurchaseIntentModel

app = FastAPI(
    title="Purchase Intent XAI API",
    version="2.0.0",
    description="Calibrated e-commerce purchase intent scoring, batch scoring, SHAP explanations, and counterfactuals.",
)


class SessionInput(BaseModel):
    Administrative: int = Field(..., ge=0)
    Administrative_Duration: float = Field(..., ge=0.0)
    Informational: int = Field(..., ge=0)
    Informational_Duration: float = Field(..., ge=0.0)
    ProductRelated: int = Field(..., ge=0)
    ProductRelated_Duration: float = Field(..., ge=0.0)
    BounceRates: float = Field(..., ge=0.0, le=1.0)
    ExitRates: float = Field(..., ge=0.0, le=1.0)
    PageValues: float = Field(..., ge=0.0)
    SpecialDay: float = Field(..., ge=0.0, le=1.0)
    Month: str
    OperatingSystems: int = Field(..., ge=0)
    Browser: int = Field(..., ge=0)
    Region: int = Field(..., ge=0)
    TrafficType: int = Field(..., ge=0)
    VisitorType: str
    Weekend: int = Field(..., ge=0, le=1)


class PredictRequest(BaseModel):
    session: SessionInput
    threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class BatchPredictRequest(BaseModel):
    sessions: List[SessionInput]
    threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)


@lru_cache(maxsize=1)
def get_model() -> PurchaseIntentModel:
    if not (config.MODEL_DIR / "best_model.joblib").exists():
        raise RuntimeError("Model artifact not found. Run `python run_pipeline.py` first.")
    return PurchaseIntentModel()


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        m = get_model()
        return {
            "status": "ok",
            "model": m.meta.get("best_model"),
            "calibration": m.meta.get("calibration_method"),
            "threshold": m.threshold,
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    m = get_model()
    th = m.threshold if req.threshold is None else float(req.threshold)
    row = pd.DataFrame([req.session.model_dump()])[config.RAW_FEATURE_COLS]
    proba = float(m.pipe.predict_proba(row)[0, 1])
    margin = abs(proba - th)
    conf = "high" if margin > 0.25 else "medium" if margin > 0.10 else "low"
    return {
        "probability": round(proba, 6),
        "will_buy": proba >= th,
        "threshold": th,
        "confidence": conf,
    }


@app.post("/predict_batch")
def predict_batch(req: BatchPredictRequest) -> dict[str, Any]:
    if not req.sessions:
        raise HTTPException(status_code=400, detail="sessions list cannot be empty")
    m = get_model()
    th = m.threshold if req.threshold is None else float(req.threshold)
    df = pd.DataFrame([s.model_dump() for s in req.sessions])[config.RAW_FEATURE_COLS]
    scored = m.predict_batch(df, threshold=th)
    return {
        "count": len(scored),
        "threshold": th,
        "predictions": [
            {"probability": round(float(p), 6), "will_buy": bool(wb)}
            for p, wb in zip(scored["probability"], scored["will_buy"])
        ],
    }


@app.post("/explain")
def explain(req: PredictRequest) -> dict[str, Any]:
    m = get_model()
    sess = req.session.model_dump()
    res = m.predict(sess, threshold=req.threshold)
    cf = m.counterfactual(sess, threshold=req.threshold)
    return {
        "probability": round(float(res["probability"]), 6),
        "will_buy": bool(res["will_buy"]),
        "threshold": float(res["threshold"]),
        "confidence": res["confidence"],
        "explanation_method": res["explanation_method"],
        "contributions": res["contributions"].round(4).to_dict("records"),
        "counterfactual": cf,
    }
