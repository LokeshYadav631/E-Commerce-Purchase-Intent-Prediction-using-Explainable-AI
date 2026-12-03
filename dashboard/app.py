"""Interactive Streamlit dashboard.  Run:  streamlit run dashboard/app.py

Reads the artifacts produced by run_pipeline.py - it never retrains.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from dashboard import ui  # noqa: E402
from dashboard.helpers import api_status, get_data, get_model, get_report  # noqa: E402
from dashboard.views import (  # noqa: E402
    batch_monitoring,
    explainability,
    insights,
    live_predict,
    overview,
    performance,
    segments,
)
from src import config  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
st.set_page_config(page_title="Purchase Intent XAI", page_icon=str(ASSETS / "icon.svg"), layout="wide")
ui.apply_theme()
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")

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


def page_overview() -> None:
    overview.render(df, meta, comp)


def page_behaviour() -> None:
    segments.render(df, scored)


def page_live() -> None:
    live_predict.render(model, df, scored)


def page_buyers() -> None:
    batch_monitoring.render_potential_buyers(model, scored)


def page_batch() -> None:
    batch_monitoring.render_batch_and_monitoring(model, scored)


def page_performance() -> None:
    performance.render(meta, comp)


def page_explain() -> None:
    explainability.render()


def page_insights() -> None:
    insights.render(df, meta)


nav = st.navigation(
    {
        "Analytics": [
            st.Page(page_overview, title="Overview", icon=":material/dashboard:", default=True),
            st.Page(page_behaviour, title="Customer behaviour", icon=":material/insights:", url_path="behaviour"),
        ],
        "Prediction": [
            st.Page(page_live, title="Live prediction", icon=":material/bolt:", url_path="live-prediction"),
            st.Page(page_buyers, title="Potential buyers", icon=":material/person_search:", url_path="potential-buyers"),
            st.Page(page_batch, title="Batch scoring & drift", icon=":material/upload_file:", url_path="batch-scoring"),
        ],
        "Model": [
            st.Page(page_performance, title="Performance & ROI", icon=":material/monitoring:", url_path="performance"),
            st.Page(page_explain, title="Explainability", icon=":material/psychology:", url_path="explainability"),
        ],
        "Business": [
            st.Page(page_insights, title="Insights & actions", icon=":material/lightbulb:", url_path="insights"),
        ],
    }
)

with st.sidebar:
    st.divider()
    online = api_status()
    st.markdown(
        f'<div class="pi-foot"><b>Model</b> {meta["best_model"]} · {meta.get("calibration_method", "uncalibrated")} calibrated<br>'
        f'<b>Explanations</b> {"SHAP" if model._shap_fn else "What-if (occlusion)"}<br>'
        f"<b>Decision threshold</b> {model.threshold:.2f}<br>"
        f'<b>Trained</b> {str(meta.get("training_date", ""))[:10]} · data {str(meta.get("data_hash", ""))[:8]}<br>'
        f'<b>API</b> {"<span style=color:#0aac23>●</span> online" if online else "<span style=color:#a3a3a3>●</span> offline"}'
        " (uvicorn api.main:app)</div>",
        unsafe_allow_html=True,
    )

nav.run()
