"""Model performance & ROI: profit simulator, evaluation curves, model table, PageValues ablation."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from dashboard.helpers import get_report
from src import config
from src.threshold import profit_curve


def render(meta: dict, comp: pd.DataFrame) -> None:
    ui.page_header(
        "Model",
        "Performance & ROI",
        "Choose the business assumptions - the simulator finds the threshold that makes the most money.",
    )

    with st.container(border=True):
        st.markdown("**:material/tune: Business assumptions** (amounts in your currency units)")
        a, b, c = st.columns(3)
        value = a.number_input("Margin per order", 1.0, 10000.0, float(config.VALUE_PER_CONVERSION), step=5.0)
        cost = b.number_input("Cost per nudge (discount, banner, ad)", 0.1, 1000.0, float(config.COST_PER_INTERVENTION), step=0.5)
        succ = c.slider("Share of nudged buyers who buy because of it", 0.05, 1.0, float(config.NUDGE_SUCCESS_RATE), 0.05)

    tp = get_report("test_predictions.csv")
    curve = profit_curve(tp.y_true, tp.proba, value=value, cost=cost, success=succ)
    best = curve.loc[curve.profit.idxmax()]
    n_buyers, n_sessions = int(tp.y_true.sum()), int(len(tp))
    everyone = value * succ * n_buyers - cost * n_sessions

    k = st.columns(4)
    k[0].metric(
        ":material/payments: Expected profit with model",
        f"{best.profit:,.0f}",
        delta=f"{best.profit - everyone:+,.0f} vs all",
        border=True,
    )
    k[1].metric(":material/campaign: Profit if you nudge everyone", f"{everyone:,.0f}", border=True)
    k[2].metric(":material/tune: Best threshold", f"{best.threshold:.2f}", border=True)
    k[3].metric(
        ":material/group: Sessions nudged",
        f"{int(best.targeted):,} / {n_sessions:,}",
        delta=f"precision {best.precision:.0%} · recall {best.recall:.0%}",
        delta_color="off",
        border=True,
    )

    with st.container(border=True):
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=curve.threshold,
                y=curve.profit,
                mode="lines",
                name="Model-targeted profit",
                line={"color": ui.BLUE, "width": 2.5},
                hovertemplate="threshold %{x:.2f}<br>profit %{y:,.0f}<extra></extra>",
            )
        )
        fig.add_hline(
            y=everyone, line_dash="dot", line_color=ui.MUTED, annotation_text="Nudge everyone", annotation_position="bottom right"
        )
        fig.add_hline(y=0, line_color=ui.GRID)
        fig.add_trace(
            go.Scatter(
                x=[best.threshold],
                y=[best.profit],
                mode="markers+text",
                name="Best",
                marker={"size": 11, "color": ui.BLUE, "line": {"width": 2, "color": "white"}},
                text=[f"best {best.threshold:.2f}"],
                textposition="top center",
                showlegend=False,
            )
        )
        fig.update_layout(
            title="Expected profit vs decision threshold (held-out test set)",
            xaxis_title="Decision threshold",
            yaxis_title="Expected profit",
        )
        ui.chart(fig, height=380)
        st.caption(
            "Profit = margin x success share x buyers nudged - cost x all sessions nudged. "
            f"The deployed threshold ({meta['threshold_profit']:.2f}) was chosen on training data only; this curve uses "
            "the unseen test set, so its peak can sit slightly elsewhere - profit is nearly flat in between."
        )

    st.markdown("#### Evaluation evidence")
    tabs = st.tabs(
        [
            "ROC & precision-recall",
            "Confusion matrix",
            "Calibration",
            "Lift & gains",
            "Threshold sensitivity",
            "Early vs full over a session",
        ]
    )
    imgs = [
        "model_01_roc_pr.png",
        "model_02_confusion.png",
        "model_05_calibration.png",
        "eval_01_lift_gains.png",
        "eval_02_threshold_sensitivity.png",
        "eval_03_session_progress.png",
    ]
    for tab, img in zip(tabs, imgs):
        with tab:
            if (config.FIG_DIR / img).exists():
                st.image(str(config.FIG_DIR / img))

    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        st.markdown("**Test-set metrics of the selected model**")
        rows = {
            "Default 0.5": "at_0.5",
            "Best F1": "at_f1_threshold",
            f"Profit-optimal ({meta['threshold_profit']:.2f})": "at_profit_threshold",
        }
        t = pd.DataFrame({k: meta["test_metrics"][v] for k, v in rows.items()}).T
        t = t.rename(
            columns={
                "accuracy": "Accuracy",
                "precision": "Precision",
                "recall": "Recall",
                "f1": "F1",
                "roc_auc": "ROC-AUC",
                "pr_auc": "PR-AUC",
                "brier": "Brier",
                "log_loss": "Log loss",
            }
        )
        st.dataframe(t.round(4))
    with right, st.container(border=True):
        st.markdown("**PageValues leakage check**")
        ab = pd.DataFrame(meta["pagevalues_ablation"]).T.rename(
            index={"with_PageValues": "With Page value", "without_PageValues": "Without Page value"},
            columns={"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "brier": "Brier"},
        )
        st.dataframe(ab.round(4))
        st.caption("Page value is only known late in a visit, so an early-session model without it is also provided.")

    with st.expander("All 12 models - every metric (cross-validation and test)"):
        cols = [c for c in ui.METRIC_COLS if c in comp.columns]
        st.dataframe(comp[cols].rename(columns=ui.METRIC_COLS).round(4), hide_index=True)
