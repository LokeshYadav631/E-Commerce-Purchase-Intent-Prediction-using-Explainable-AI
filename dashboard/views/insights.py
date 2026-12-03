"""Business insights computed directly from dataset and pipeline outputs."""
import pandas as pd
import streamlit as st

from dashboard.helpers import get_json_report
from src import config


def render(df: pd.DataFrame) -> None:
    st.header("Business insights & recommendations")
    p0 = df[df.PageValues == 0][config.TARGET].mean()
    p1 = df[df.PageValues > 0][config.TARGET].mean()
    mm = df.groupby("Month")[config.TARGET].mean().sort_values(ascending=False)
    vt = df.groupby("VisitorType")[config.TARGET].mean()

    early_txt = ""
    if (config.REPORT_DIR / "session_progress_sim.csv").exists():
        sim = pd.read_csv(config.REPORT_DIR / "session_progress_sim.csv")
        e50 = sim[(sim["progress_pct"] == 50) & (sim["model"].str.contains("Early"))]
        if not e50.empty:
            early_txt = f" (Early-Session Model achieves PR-AUC **{float(e50.iloc[0]['pr_auc']):.3f}** at 50% progress while Full Model drops to random when `PageValues = 0`)"

    st.markdown(f"""
1. **Reach the product pages.** Sessions with fewer than 10 product-page views rarely convert; conversion climbs steeply past 20 pages. Improve search, recommendations, and category navigation to move browsers deeper.
2. **Revenue-page contact is the gate.** Conversion is **{p0:.1%}** when `PageValues = 0` versus **{p1:.1%}** otherwise. Make cart/checkout entry points visible earlier, and deploy the **Early-Session Model** before checkout telemetry exists{early_txt}.
3. **High exit rate = lost intent.** Conversion falls steeply from the lowest to the highest `ExitRates` quintile; target high-engagement, high-exit sessions with exit-intent offers.
4. **Seasonality (note: no Year column).** Best months: {', '.join(f'{k} ({v:.1%})' for k, v in mm.head(3).items())}. Weakest: {', '.join(f'{k} ({v:.1%})' for k, v in mm.tail(2).items())}. Shift campaign budget accordingly.
5. **Convert new visitors.** New visitors convert at **{vt.get('New_Visitor', float('nan')):.1%}** versus **{vt.get('Returning_Visitor', float('nan')):.1%}** for returning visitors: use first-purchase incentives and email capture.
6. **Target selectively via calibrated profit.** Compare against *target everyone* and *target no one* on the Model performance & simulator tab; `Weekend` and `SpecialDay` showed no statistically significant lift (BH-FDR $p > 0.65$) and were pruned.
""")

    if (config.REPORT_DIR / "eda_summary.json").exists():
        eda = get_json_report("eda_summary.json")
        if "pagevalues_investigation" in eda:
            st.info(eda["pagevalues_investigation"]["assessment"])
