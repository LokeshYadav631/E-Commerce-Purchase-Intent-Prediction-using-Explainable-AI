"""Business insights & recommended actions - every number computed from the data and pipeline outputs."""

import pandas as pd
import streamlit as st

from dashboard import ui
from dashboard.helpers import get_report
from src import config

T = config.TARGET


def _card(icon: str, kicker: str, title: str, number: str, number_label: str, action: str) -> None:
    with st.container(border=True):
        st.markdown(f'<div class="pi-step">{kicker}</div>', unsafe_allow_html=True)
        st.markdown(f"#### {icon} {title}")
        st.metric(number_label, number)
        st.markdown(f"**Action:** {action}")


def render(df: pd.DataFrame, meta: dict) -> None:
    ui.page_header(
        "Business",
        "Insights & recommended actions",
        "What the data says about buying behaviour, and what an e-commerce team should do about it.",
    )

    p0 = df.loc[df.PageValues == 0, T].mean()
    p1 = df.loc[df.PageValues > 0, T].mean()
    shallow = df.loc[df.ProductRelated <= 5, T].mean()
    deep = df.loc[df.ProductRelated > 40, T].mean()
    q = pd.qcut(df.ExitRates, 5, labels=False, duplicates="drop")
    ex_lo, ex_hi = df.loc[q == q.min(), T].mean(), df.loc[q == q.max(), T].mean()
    mm = df.groupby("Month")[T].mean().sort_values(ascending=False)
    vt = df.groupby("VisitorType")[T].mean()
    k15 = None
    if (config.REPORT_DIR / "precision_at_k.csv").exists():
        pk = get_report("precision_at_k.csv")
        r = pk[(pk.model == "Full Model") & (pk.top_k_pct == 15)]
        k15 = r.iloc[0] if not r.empty else None

    st.info(
        "**Bottom line:** buying intent is visible in behaviour. Focus nudges on the sessions the model ranks highest "
        "and on visitors who browse deeply but exit - not on everyone.",
        icon=":material/lightbulb:",
    )

    rows = [st.columns(3), st.columns(3)]
    with rows[0][0]:
        _card(
            ":material/door_open:",
            "INSIGHT 1 · FUNNEL",
            "Revenue-page contact is the gate",
            f"{p1:.0%} vs {p0:.0%}",
            "Conversion after vs without reaching a revenue page",
            "Surface cart, offers and checkout links earlier on product pages.",
        )
    with rows[0][1]:
        _card(
            ":material/inventory_2:",
            "INSIGHT 2 · ENGAGEMENT",
            "Deeper browsing, more buying",
            f"{deep:.0%} vs {shallow:.0%}",
            "Conversion at 40+ vs 0-5 product pages",
            "Improve search, recommendations and 'related items' to pull visitors deeper.",
        )
    with rows[0][2]:
        _card(
            ":material/logout:",
            "INSIGHT 3 · EXITS",
            "High exit rate = lost intent",
            f"{ex_lo:.0%} vs {ex_hi:.0%}",
            "Conversion: lowest vs highest exit-rate fifth",
            "Trigger exit-intent offers (free shipping) for engaged sessions about to leave.",
        )
    with rows[1][0]:
        _card(
            ":material/calendar_month:",
            "INSIGHT 4 · SEASON",
            f"{mm.index[0]} is the peak month",
            ", ".join(f"{m}" for m in mm.head(3).index),
            "Best months by conversion",
            f"Weight campaign budget to {mm.index[0]}; weakest is {mm.index[-1]} ({mm.iloc[-1]:.0%}).",
        )
    with rows[1][1]:
        _card(
            ":material/person_add:",
            "INSIGHT 5 · VISITORS",
            "New visitors under-convert",
            f"{vt.get('New_Visitor', float('nan')):.0%} vs {vt.get('Returning_Visitor', float('nan')):.0%}",
            "New vs returning visitor conversion",
            "First-order discount and email capture for new visitors.",
        )
    with rows[1][2]:
        if k15 is not None:
            _card(
                ":material/target:",
                "INSIGHT 6 · TARGETING",
                "Target the top 15% only",
                f"{k15.recall_captured:.0%} of buyers",
                f"captured at {k15.precision_at_k:.0%} precision ({k15.lift:.1f}x lift)",
                "Send nudges to the highest-scored sessions; skip the rest to save cost.",
            )

    with st.container(border=True):
        st.markdown("**:material/schedule: Two-stage scoring during a visit**")
        st.markdown(
            "- **First half of the visit** (no revenue page yet): use the *early-session model* - it does not need Page value.\n"
            "- **After a revenue page is reached**: switch to the *full model*, which is far more accurate.\n"
            f"- Act on sessions above the profit-optimal threshold **{meta['threshold_profit']:.2f}**; "
            "the Performance & ROI page lets you re-run this with your own margin and nudge cost.\n"
            "- Weekend and special-day timing showed **no significant effect**, so they are not used for targeting."
        )
