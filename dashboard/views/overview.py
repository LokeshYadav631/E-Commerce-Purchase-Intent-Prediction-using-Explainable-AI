"""Overview page: headline KPIs, model ranking, full vs early-session model, how the system works."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from dashboard.helpers import get_report
from src import config

HIDDEN_MODELS = {"Majority Dummy"}


def render(df: pd.DataFrame, meta: dict, comp: pd.DataFrame) -> None:
    tm = meta["test_metrics"]["at_profit_threshold"]
    conv = df[config.TARGET].mean()
    ui.hero(
        "E-commerce analytics · Explainable AI",
        "Who is about to buy - and why?",
        f"A calibrated <b>{meta['best_model']}</b> model scores every browsing session for purchase intent, "
        "explains each score with SHAP and LIME, and turns it into a profit-optimal targeting decision.",
    )

    k = st.columns(6)
    k[0].metric(":material/groups: Sessions", f"{len(df):,}", border=True)
    k[1].metric(":material/shopping_cart: Conversion", f"{conv:.1%}", border=True)
    k[2].metric(
        ":material/target: Recall",
        f"{tm['recall']:.1%}",
        border=True,
        help=f"Share of real buyers flagged on the held-out test set at threshold {meta['threshold_profit']:.2f}.",
    )
    k[3].metric(":material/show_chart: ROC-AUC", f"{tm['roc_auc']:.3f}", border=True, help="Held-out test set.")
    k[4].metric(
        ":material/stacked_line_chart: PR-AUC",
        f"{tm['pr_auc']:.3f}",
        border=True,
        delta=f"{tm['pr_auc'] / conv:.1f}x random",
        delta_color="off",
        help="Precision-recall AUC on the test set; a random model scores the conversion rate.",
    )
    k[5].metric(
        ":material/verified: Brier",
        f"{tm['brier']:.3f}",
        border=True,
        help="Calibration error of the probabilities (lower is better).",
    )

    st.info(
        f'Only **{conv:.1%}** of sessions buy, so predicting "no purchase" for everyone is already '
        f"{meta['majority_class_accuracy']:.0%} accurate - and useless. Models are judged on **PR-AUC and recall** instead.",
        icon=":material/info:",
    )

    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        c = comp[~comp["model"].isin(HIDDEN_MODELS)].sort_values("cv_pr_auc")
        sel = c["model"] == meta["best_model"]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=c["cv_pr_auc"],
                y=c["model"],
                mode="markers+text",
                name="PR-AUC (CV)",
                marker={"size": 12, "color": [ui.BLUE if s else ui.MUTED for s in sel], "line": {"width": 2, "color": "white"}},
                error_x={"type": "data", "array": c["cv_pr_auc_std"], "color": "#c8c8c8", "thickness": 1.5, "width": 0},
                text=[f"   {v:.3f}" for v in c["cv_pr_auc"]],
                textposition="middle right",
                textfont={"color": ui.TEXT_2},
                hovertemplate="<b>%{y}</b><br>PR-AUC (CV): %{x:.4f}<extra></extra>",
            )
        )
        fig.update_layout(
            title=f"Model ranking - PR-AUC, 5x3 cross-validation (blue = selected {meta['best_model']})",
            xaxis={"title": "PR-AUC (higher is better) - bars show +/- 1 std", "range": [0.74, 0.89]},
            showlegend=False,
        )
        ui.chart(fig, height=430)

    with right, st.container(border=True):
        early_path = config.REPORT_DIR / "early_session_comparison.csv"
        if early_path.exists():
            e = get_report("early_session_comparison.csv")
            labels = ["Full model", "Early-session model"]
            fig = go.Figure()
            for metric, name, color in [("roc_auc", "ROC-AUC", ui.BLUE), ("pr_auc", "PR-AUC", ui.ORANGE)]:
                fig.add_trace(
                    go.Bar(
                        name=name,
                        x=labels,
                        y=e[metric].values[:2],
                        marker_color=color,
                        text=[f"{v:.2f}" for v in e[metric].values[:2]],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
            fig.update_layout(
                title="Full vs early-session model (test set)", barmode="group", yaxis={"range": [0, 1.1], "title": ""}
            )
            ui.chart(ui.style_bars(fig), height=300)
            st.caption(
                "The early-session model works **without PageValues**, which is only known near checkout - "
                "so it can score a visitor in the first half of the visit."
            )

    st.markdown("#### How the system works")
    steps = st.columns(5)
    cards = [
        ("01 · DATA", "12,000 sessions", "Page views, time on page, bounce/exit rates, traffic source, visitor type."),
        ("02 · FEATURES", "Behaviour signals", "12 engineered features such as time per product page and exit-adjusted value."),
        (
            "03 · MODELS",
            "12 models compared",
            "LR, Decision Tree, RF, XGBoost, LightGBM, CatBoost + ensembles, tuned with Optuna.",
        ),
        ("04 · EXPLAIN", "SHAP + LIME", "Every score comes with the behaviours that pushed it up or down."),
        (
            "05 · ACT",
            "Profit threshold",
            f"Target sessions above {meta['threshold_profit']:.2f} - chosen from margin vs nudge cost.",
        ),
    ]
    for col, (step, title, body) in zip(steps, cards):
        with col:
            ui.info_card(step, title, body)

    with st.expander("Full model comparison table (all metrics)"):
        cols = [c for c in ui.METRIC_COLS if c in comp.columns]
        st.dataframe(comp[cols].rename(columns=ui.METRIC_COLS).round(4), hide_index=True)
