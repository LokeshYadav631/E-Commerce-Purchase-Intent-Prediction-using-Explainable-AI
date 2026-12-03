"""FastAPI inference & explanation service for E-Commerce Purchase Intent Prediction."""

import logging
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src import config
from src.predict import PurchaseIntentModel

logger = logging.getLogger("purchase_intent_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the model + SHAP explainer once at startup, not on every request."""
    try:
        get_model()
        logger.info("Model loaded at startup")
    except RuntimeError as exc:  # artifacts missing -> /health reports 503
        logger.error("Startup model load failed: %s", exc)
    yield


app = FastAPI(
    lifespan=lifespan,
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


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Structured request logging: method, path, status, latency."""
    start = time.perf_counter()
    response = await call_next(request)
    logger.info(
        "%s %s -> %d (%.1f ms)", request.method, request.url.path, response.status_code, (time.perf_counter() - start) * 1000
    )
    return response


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
    """Score one session: prediction, calibrated probability, confidence and top contributing behaviours."""
    m = get_model()
    res = m.predict(req.session.model_dump(), threshold=req.threshold, top_k=5)
    top = res["contributions"].copy()
    top["value"] = top["value"].map(lambda v: round(float(v), 4) if isinstance(v, (int, float)) else str(v))
    top["contribution"] = top["contribution"].astype(float).round(4)
    top["direction"] = top["contribution"].map(lambda c: "towards purchase" if c > 0 else "away from purchase")
    logger.info("predict: proba=%.4f threshold=%.3f", res["probability"], res["threshold"])
    return {
        "prediction": "Purchase" if res["will_buy"] else "No purchase",
        "probability": round(float(res["probability"]), 6),
        "will_buy": bool(res["will_buy"]),
        "threshold": float(res["threshold"]),
        "confidence": res["confidence"],
        "explanation_method": res["explanation_method"],
        "top_features": top.to_dict("records"),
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
            {"probability": round(float(p), 6), "will_buy": bool(wb)} for p, wb in zip(scored["probability"], scored["will_buy"])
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
