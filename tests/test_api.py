import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.main import app, get_model

client = TestClient(app)


def _sample_session() -> dict:
    m = get_model()
    return dict(m.meta["baseline_session"])


def test_api_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "threshold" in body and "model" in body


def test_api_predict_single():
    r = client.post("/predict", json={"session": _sample_session()})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert isinstance(body["will_buy"], bool)
    assert body["prediction"] in {"Purchase", "No purchase"}
    assert body["confidence"] in {"low", "medium", "high"}
    assert 1 <= len(body["top_features"]) <= 5
    assert {"feature", "value", "contribution", "direction"} <= set(body["top_features"][0])


def test_api_predict_unknown_category_is_handled():
    sess = _sample_session()
    sess["Browser"] = 999  # unseen category -> OneHotEncoder(handle_unknown="ignore")
    sess["VisitorType"] = "Brand_New_Type"
    r = client.post("/predict", json={"session": sess})
    assert r.status_code == 200
    assert 0.0 <= r.json()["probability"] <= 1.0


def test_api_predict_validation_error():
    bad = _sample_session()
    bad["ProductRelated"] = -5
    r = client.post("/predict", json={"session": bad})
    assert r.status_code == 422


def test_api_predict_batch():
    s = _sample_session()
    r = client.post("/predict_batch", json={"sessions": [s, s]})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2


def test_api_explain_endpoint():
    r = client.post("/explain", json={"session": _sample_session()})
    assert r.status_code == 200
    body = r.json()
    assert len(body["contributions"]) > 0
    assert "counterfactual" in body
