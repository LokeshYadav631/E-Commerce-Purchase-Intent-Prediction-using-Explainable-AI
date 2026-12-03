"""Step 8 - interactive Streamlit dashboard.  Run:  streamlit run dashboard/app.py
Reads artifacts produced by run_pipeline.py — never retrains."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from dashboard.helpers import get_data, get_model, get_report
from dashboard.views import (
    batch_monitoring,
    explainability,
    insights,
    live_predict,
    overview,
    performance,
    segments,
)
from src import config

st.set_page_config(page_title="Purchase Intent XAI", page_icon="🛒", layout="wide")

required = [
    config.MODEL_DIR / "best_model.joblib",
    config.MODEL_DIR / "metadata.json",
    config.REPORT_DIR / "model_comparison.csv",
    config.REPORT_DIR / "test_sessions_scored.csv",
]
if any(not p.exists() for p in required):
    st.error("Required model or report artifacts are missing. Run `python run_pipeline.py` first.")
    st.stop()

model, df = get_model(), get_data()
meta = model.meta
comp = get_report("model_comparison.csv")
scored = get_report("test_sessions_scored.csv")

PAGES = [
    "Overview",
    "Behaviour analytics & segments",
    "Live prediction",
    "Batch scoring & monitoring",
    "Potential buyers",
    "Model performance & simulator",
    "Explainability",
    "Business insights",
]
qp_page = st.query_params.get("page", "Overview")
default_idx = PAGES.index(qp_page) if qp_page in PAGES else 0

st.sidebar.title("🛒 Purchase Intent XAI")
page = st.sidebar.radio("Section", PAGES, index=default_idx)
st.sidebar.caption(
    f"Model: **{meta['best_model']}** ({meta.get('calibration_method', 'uncalibrated')})  \n"
    f"Explanations: **{'SHAP' if model._shap_fn else 'What-if (occlusion)'}**"
)

if page == "Overview":
    overview.render(df, meta, comp)
elif page == "Behaviour analytics & segments":
    segments.render(df, scored)
elif page == "Live prediction":
    live_predict.render(model, df, scored)
elif page == "Batch scoring & monitoring":
    batch_monitoring.render_batch_and_monitoring(model, scored)
elif page == "Potential buyers":
    batch_monitoring.render_potential_buyers(model, scored)
elif page == "Model performance & simulator":
    performance.render(meta, comp)
elif page == "Explainability":
    explainability.render()
else:
    insights.render(df)
