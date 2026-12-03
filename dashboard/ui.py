"""Shared look and feel for the dashboard: CSS, Plotly template, colours, friendly names, page headers."""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ---------------------------------------------------------------- colours
# Categorical order validated for colour-blind safety (blue, orange, aqua).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = [BLUE, ORANGE, AQUA]
MUTED = "#a3a3a3"  # "other" / non-buyer / non-selected
RED = "#ec4647"  # diverging pole: pushes away from purchase
TEXT, TEXT_2 = "#191919", "#666666"
GRID = "#ececec"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
FUNNEL_BLUE = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
OUTCOME_COLORS = {"Purchase": BLUE, "No purchase": MUTED}
VISITOR_COLORS = {"Returning visitor": BLUE, "New visitor": ORANGE, "Other": AQUA}
MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# ---------------------------------------------------------------- friendly labels
FEATURE_NAMES = {
    "Administrative": "Account pages viewed",
    "Administrative_Duration": "Time on account pages (s)",
    "Informational": "Info pages viewed",
    "Informational_Duration": "Time on info pages (s)",
    "ProductRelated": "Product pages viewed",
    "ProductRelated_Duration": "Time on product pages (s)",
    "BounceRates": "Bounce rate",
    "ExitRates": "Exit rate",
    "PageValues": "Page value",
    "SpecialDay": "Closeness to special day",
    "Month": "Month",
    "OperatingSystems": "Operating system",
    "Browser": "Browser",
    "Region": "Region",
    "TrafficType": "Traffic source",
    "VisitorType": "Visitor type",
    "Weekend": "Weekend visit",
    "TotalPages": "Total pages viewed",
    "TotalDuration": "Total session time",
    "AvgTimePerPage": "Avg time per page",
    "ProductPageShare": "Share of pages that are products",
    "ProductTimeShare": "Share of time on products",
    "AvgTimePerProductPage": "Avg time per product page",
    "ExitBounceGap": "Exit - bounce gap",
    "HasPageValue": "Reached a revenue page",
    "IsReturning": "Returning visitor",
    "ProductExitInteraction": "Product pages x exit rate",
    "PageValueXProducts": "Page value x product pages",
    "ValuePerExit": "Page value per exit",
}
VISITOR_NAMES = {"Returning_Visitor": "Returning visitor", "New_Visitor": "New visitor", "Other": "Other"}
METRIC_COLS = {
    "model": "Model",
    "cv_accuracy": "Accuracy (CV)",
    "cv_precision": "Precision (CV)",
    "cv_recall": "Recall (CV)",
    "cv_f1": "F1 (CV)",
    "cv_roc_auc": "ROC-AUC (CV)",
    "cv_pr_auc": "PR-AUC (CV)",
    "cv_pr_auc_std": "PR-AUC std (CV)",
    "test_accuracy": "Accuracy (test)",
    "test_precision": "Precision (test)",
    "test_recall": "Recall (test)",
    "test_f1": "F1 (test)",
    "test_roc_auc": "ROC-AUC (test)",
    "test_pr_auc": "PR-AUC (test)",
    "test_brier": "Brier (test)",
    "test_log_loss": "Log loss (test)",
}


def nice(name: str) -> str:
    """Human-readable name for a raw or engineered feature (one-hot names like Month_Nov kept readable)."""
    if name in FEATURE_NAMES:
        return FEATURE_NAMES[name]
    for raw, label in FEATURE_NAMES.items():
        if name.startswith(raw + "_"):
            return f"{label} = {name[len(raw) + 1:]}"
    return name.replace("_", " ")


# ---------------------------------------------------------------- plotly template
def _register_template() -> None:
    tpl = go.layout.Template()
    tpl.layout = go.Layout(
        font={"family": "Inter, 'Segoe UI', system-ui, sans-serif", "size": 13, "color": TEXT},
        title={"font": {"size": 15, "color": TEXT}, "x": 0, "xanchor": "left", "y": 0.97},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=SERIES,
        margin={"l": 10, "r": 10, "t": 48, "b": 10},
        xaxis={
            "gridcolor": GRID,
            "zeroline": False,
            "linecolor": GRID,
            "tickfont": {"color": TEXT_2},
            "title_font": {"color": TEXT_2},
        },
        yaxis={
            "gridcolor": GRID,
            "zeroline": False,
            "linecolor": GRID,
            "tickfont": {"color": TEXT_2},
            "title_font": {"color": TEXT_2},
        },
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "right", "x": 1, "title": {"text": ""}},
        hoverlabel={"bgcolor": "white", "bordercolor": GRID, "font": {"color": TEXT, "size": 12}},
        bargap=0.25,
    )
    pio.templates["purchase_intent"] = tpl
    pio.templates.default = "plotly_white+purchase_intent"


_register_template()


def style_bars(fig: go.Figure) -> go.Figure:
    """Thin surface gap between bars and a clean hover."""
    fig.update_traces(marker_line_width=2, marker_line_color="white", selector={"type": "bar"})
    return fig


def chart(fig: go.Figure, height: int | None = None) -> None:
    """Render a Plotly figure with the house style and no Plotly logo/toolbar clutter."""
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


# ---------------------------------------------------------------- CSS + page chrome
CSS = """
<style>
html, body, [class*="css"] { font-family: Inter, 'Segoe UI', system-ui, sans-serif; }
[data-testid="stAppViewContainer"] { background: #f6f7f9; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1320px; }
[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #ececec; }
div[data-testid="stMetric"] { background: #ffffff; border-radius: 12px; }
div[data-testid="stMetricValue"] { font-size: 1.65rem; font-weight: 650; color: #191919; }
div[data-testid="stMetricLabel"] p { color: #666666; font-size: 0.85rem; }
div[data-testid="stVerticalBlockBorderWrapper"] { background: #ffffff; border-radius: 12px; }
.pi-hero { background: linear-gradient(120deg, #0e3d7e 0%, #1b64be 55%, #338ced 100%);
           color: #fff; border-radius: 16px; padding: 26px 30px 22px; margin-bottom: 18px; }
.pi-hero .eyebrow { text-transform: uppercase; letter-spacing: .08em; font-size: .75rem; opacity: .85; }
.pi-hero h1 { color: #fff; font-size: 1.85rem; line-height: 1.2; margin: 4px 0 6px; padding: 0; }
.pi-hero p { color: #e6f0fd; margin: 0; font-size: .98rem; max-width: 900px; }
.pi-head { margin: 0 0 14px; }
.pi-head .eyebrow { text-transform: uppercase; letter-spacing: .08em; font-size: .72rem; color: #1b64be; font-weight: 600; }
.pi-head h2 { font-size: 1.6rem; margin: 2px 0 4px; padding: 0; color: #191919; }
.pi-head p { color: #666666; margin: 0; }
.pi-verdict { border-radius: 12px; padding: 14px 16px; font-weight: 600; margin: 6px 0 4px; }
.pi-verdict.buy { background: #e8f1fc; color: #0f4a96; border: 1px solid #b6d5f8; }
.pi-verdict.nobuy { background: #f3f3f3; color: #3d3d3d; border: 1px solid #e0e0e0; }
.pi-step { font-size: .8rem; color: #1b64be; font-weight: 700; letter-spacing: .05em; }
.pi-card-title { font-weight: 650; font-size: 1.02rem; margin: 2px 0 4px; color: #191919; }
.pi-muted { color: #666666; font-size: .9rem; }
.pi-pill { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .75rem; font-weight: 600;
           background: #e8f1fc; color: #0f4a96; margin-right: 6px; }
.pi-foot { color: #8a8a8a; font-size: .78rem; line-height: 1.5; }
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="pi-hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def page_header(eyebrow: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="pi-head"><div class="eyebrow">{eyebrow}</div><h2>{title}</h2><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def verdict(text: str, positive: bool) -> None:
    st.markdown(f'<div class="pi-verdict {"buy" if positive else "nobuy"}">{text}</div>', unsafe_allow_html=True)


def info_card(step: str, title: str, body: str) -> None:
    with st.container(border=True):
        st.markdown(
            f'<div class="pi-step">{step}</div><div class="pi-card-title">{title}</div><div class="pi-muted">{body}</div>',
            unsafe_allow_html=True,
        )
