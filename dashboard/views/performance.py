"""Model performance, calibration, business profit simulator, and PageValues ablation."""
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.helpers import get_report
from src import config
from src.threshold import profit_curve


def render(meta: dict, comp: pd.DataFrame) -> None:
    st.header("Model comparison & calibration")
    st.dataframe(comp.round(4), hide_index=True)

    c1, c2 = st.columns(2)
    if (config.FIG_DIR / "model_01_roc_pr.png").exists():
        c1.image(str(config.FIG_DIR / "model_01_roc_pr.png"), caption="ROC & Precision-Recall curves (test)")
    if (config.FIG_DIR / "model_05_calibration.png").exists():
        c2.image(str(config.FIG_DIR / "model_05_calibration.png"), caption="Calibration reliability diagrams")

    st.header("Business simulator: optimize operating point")
    a, b, c = st.columns(3)
    value = a.number_input("Margin per order", 1.0, 1000.0, float(config.VALUE_PER_CONVERSION))
    cost = b.number_input("Cost per intervention", 0.1, 100.0, float(config.COST_PER_INTERVENTION))
    succ = c.slider("Nudge success rate", 0.05, 1.0, float(config.NUDGE_SUCCESS_RATE), 0.05)

    tp = get_report("test_predictions.csv")
    curve = profit_curve(tp.y_true, tp.proba, value=value, cost=cost, success=succ)
    best_row = curve.loc[curve.profit.idxmax()]

    # Baselines: target everyone vs target no one
    total_buyers = int(tp.y_true.sum())
    total_sessions = int(len(tp))
    profit_everyone = value * succ * total_buyers - cost * total_sessions
    profit_nobody = 0.0

    fig = px.line(curve, x="threshold", y="profit", title="Expected profit vs decision threshold (test set)")
    fig.add_vline(x=best_row.threshold, line_dash="dash", line_color="red")
    fig.add_hline(y=profit_everyone, line_dash="dot", line_color="grey", annotation_text="Target everyone")
    st.plotly_chart(fig)

    k = st.columns(5)
    k[0].metric("Best threshold", f"{best_row.threshold:.2f}")
    k[1].metric("Model profit", f"{best_row.profit:,.0f}")
    k[2].metric("Target everyone profit", f"{profit_everyone:,.0f}", delta=f"{best_row.profit - profit_everyone:+,.0f} gain")
    k[3].metric("Target no one profit", f"{profit_nobody:,.0f}")
    k[4].metric("Sessions targeted", f"{int(best_row.targeted):,} / {total_sessions:,}")

    k2 = st.columns(2)
    k2[0].metric("Precision at optimal", f"{best_row.precision:.1%}")
    k2[1].metric("Recall at optimal", f"{best_row.recall:.1%}")

    st.caption(
        "profit = margin × success rate × true positives − cost × all targeted sessions. "
        "Model calibration ensures predicted probabilities align with true conversion risk."
    )

    ab = meta["pagevalues_ablation"]
    st.subheader("PageValues ablation (deployment-leakage check)")
    st.table(pd.DataFrame(ab).T.round(4))

    for img, cap in [
        ("eval_01_lift_gains.png", "Cumulative Gains & Lift"),
        ("eval_02_threshold_sensitivity.png", "Threshold Sensitivity Heatmap"),
        ("eval_03_session_progress.png", "Session-Progress Simulation (25%-100%)"),
    ]:
        if (config.FIG_DIR / img).exists():
            st.image(str(config.FIG_DIR / img), caption=cap)
