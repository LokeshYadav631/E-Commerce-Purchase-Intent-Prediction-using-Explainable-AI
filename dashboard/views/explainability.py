"""Explainability: global SHAP + permutation importance, SHAP plots, worked local cases, LIME agreement, model card."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from dashboard.helpers import get_json_report, get_report
from src import config

CASES = {
    "tp": ("Correct buyer", "Predicted to buy and did."),
    "tn": ("Correct non-buyer", "Predicted not to buy and didn't."),
    "fp": ("False alarm", "Predicted to buy but left."),
    "fn": ("Missed buyer", "Predicted not to buy but bought."),
}


def _importance_bar(df: pd.DataFrame, x: str, title: str, err: str | None = None, color: str = ui.BLUE) -> go.Figure:
    d = df.head(12).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=d[x],
            y=d["feature"].map(ui.nice),
            orientation="h",
            marker_color=color,
            error_x={"type": "data", "array": d[err], "color": "#bdbdbd"} if err else None,
            hovertemplate="<b>%{y}</b><br>%{x:.3f}<extra></extra>",
        )
    )
    fig.update_layout(title=title, showlegend=False)
    return ui.style_bars(fig)


def _local_bar(drivers: list[dict]) -> go.Figure:
    d = pd.DataFrame(drivers).iloc[::-1]
    colors = [ui.BLUE if v > 0 else ui.RED for v in d["contribution"]]
    fig = go.Figure(
        go.Bar(
            x=d["contribution"],
            y=d["feature"].map(ui.nice),
            orientation="h",
            marker_color=colors,
            hovertemplate="<b>%{y}</b><br>effect %{x:+.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color=ui.TEXT_2, line_width=1)
    fig.update_layout(title="Top drivers - blue raises, red lowers the probability", showlegend=False, xaxis_title="SHAP effect")
    return ui.style_bars(fig)


def render() -> None:
    ui.page_header(
        "Model", "Explainability", "What the model has learned overall, and why it scored individual sessions the way it did."
    )

    a, b = st.columns(2)
    with a, st.container(border=True):
        ui.chart(
            _importance_bar(get_report("shap_global_importance.csv"), "mean_abs_shap", "SHAP: average impact on each prediction"),
            height=420,
        )
    with b, st.container(border=True):
        ui.chart(
            _importance_bar(
                get_report("permutation_importance.csv"),
                "importance",
                "Permutation: PR-AUC lost when a column is shuffled",
                err="std",
                color=ui.ORANGE,
            ),
            height=420,
        )
    st.caption(
        "Two independent methods agree: whether the visitor reached a revenue page (Page value), "
        "how many product pages they viewed, and their exit rate drive purchase intent."
    )

    with st.container(border=True):
        st.markdown("**:material/person_search: Individual explanations - one example of each outcome**")
        ex = get_json_report("sample_local_explanations.json")
        keys = [k for k in CASES if k in ex]
        tabs = st.tabs([CASES[k][0] for k in keys])
        for tab, k in zip(tabs, keys):
            v = ex[k]
            with tab:
                c1, c2 = st.columns([1, 2])
                c1.metric("Predicted probability", f"{v['probability']:.0%}", border=True)
                c1.metric("Actual outcome", "Purchased" if v["actual"] else "No purchase", border=True)
                c1.caption(CASES[k][1])
                with c2:
                    ui.chart(_local_bar(v["top_drivers"]), height=300)

    st.markdown("#### SHAP plots")
    t = st.tabs(["Summary (beeswarm)", "Mean importance", "Dependence (top 5)", "Strongest interaction", "LIME example"])
    for tab, img in zip(
        t,
        [
            "xai_01_shap_beeswarm.png",
            "xai_02_shap_bar.png",
            "xai_05_shap_dependence_top5.png",
            "xai_06_shap_interaction_top_pair.png",
            "xai_04_lime_sample.png",
        ],
    ):
        with tab:
            if (config.FIG_DIR / img).exists():
                st.image(str(config.FIG_DIR / img))

    if (config.REPORT_DIR / "xai_consistency_and_lime.json").exists():
        cons = get_json_report("xai_consistency_and_lime.json")
        with st.container(border=True):
            st.markdown("**:material/rule: Are the explanations trustworthy?**")
            m = st.columns(3)
            m[0].metric(
                "SHAP vs permutation rank agreement",
                f"{cons.get('shap_vs_permutation_spearman', 0):.2f}",
                help="Spearman correlation of the two importance rankings (1 = identical).",
                border=True,
            )
            m[1].metric(
                "LIME stability across 5 seeds",
                f"{cons.get('lime_stability_top5_jaccard_mean', 0):.2f}",
                help="Overlap of LIME's top-5 features between runs (1 = identical).",
                border=True,
            )
            loc = pd.DataFrame(cons.get("lime_vs_shap_local", []))
            if not loc.empty:
                m[2].metric(
                    "LIME vs SHAP agreement (avg)",
                    f"{loc['spearman_abs_corr'].mean():.2f}",
                    border=True,
                    help="Average rank correlation between LIME and SHAP on the four example sessions.",
                )

    with st.expander("Model card - intended use and limitations", icon=":material/description:"):
        mc = config.ROOT / "MODEL_CARD.md"
        st.markdown(
            mc.read_text(encoding="utf-8")
            if mc.exists()
            else "**Intended use:** rank sessions by purchase likelihood for low-cost nudges. "
            "**Not for:** individual pricing, credit or eligibility decisions."
        )
