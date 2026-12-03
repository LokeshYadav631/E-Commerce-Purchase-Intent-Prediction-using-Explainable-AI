"""Behaviour analytics & Segment explorer with predicted-vs-actual and segment calibration."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss
import streamlit as st

from dashboard.helpers import get_report
from src import config


def render(df: pd.DataFrame, scored: pd.DataFrame) -> None:
    st.header("Behaviour analytics & segment explorer")
    f1, f2, f3, f4 = st.columns(4)
    months = f1.multiselect("Month", sorted(df.Month.unique()), default=sorted(df.Month.unique()))
    vts = f2.multiselect("Visitor type", sorted(df.VisitorType.unique()), default=sorted(df.VisitorType.unique()))
    tts = f3.multiselect("TrafficType (optional)", sorted(df.TrafficType.unique().tolist()), default=sorted(df.TrafficType.unique().tolist()))
    wk = f4.selectbox("Day type", ["All", "Weekend", "Weekday"])

    d = df[df.Month.isin(months) & df.VisitorType.isin(vts) & df.TrafficType.isin(tts)]
    ds = scored[scored.Month.isin(months) & scored.VisitorType.isin(vts) & scored.TrafficType.isin(tts)]
    if wk != "All":
        flag = 1 if wk == "Weekend" else 0
        d = d[d.Weekend == flag]
        ds = ds[ds.Weekend == flag]
    if d.empty:
        st.warning("No sessions match the filters.")
        st.stop()

    k = st.columns(4)
    k[0].metric("Sessions (full data)", f"{len(d):,}")
    k[1].metric("Conversion rate", f"{d[config.TARGET].mean():.1%}")
    k[2].metric("Avg product pages", f"{d.ProductRelated.mean():.1f}")
    k[3].metric("Held-out test rows in segment", f"{len(ds):,}")

    a, b = st.columns(2)
    m = d.groupby("Month")[config.TARGET].mean().reset_index()
    a.plotly_chart(px.bar(m, x="Month", y=config.TARGET, title="Conversion rate by month",
                          category_orders={"Month": ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]}))
    v = d.groupby("VisitorType")[config.TARGET].mean().reset_index()
    b.plotly_chart(px.bar(v, x="VisitorType", y=config.TARGET, title="Conversion rate by visitor type"))

    funnel = pd.DataFrame({
        "stage": ["All sessions", "Viewed 10+ product pages", "Touched a revenue page (PageValues>0)", "Purchased"],
        "sessions": [len(d), int((d.ProductRelated >= 10).sum()), int((d.PageValues > 0).sum()), int(d[config.TARGET].sum())],
    })
    st.plotly_chart(px.funnel(funnel, x="sessions", y="stage", title="Session conversion funnel"))

    c, e = st.columns(2)
    d2 = d.assign(Outcome=d[config.TARGET].map({0: "No purchase", 1: "Purchase"}))
    c.plotly_chart(px.scatter(d2.sample(min(2500, len(d2)), random_state=1), x="ProductRelated", y="ExitRates", color="Outcome",
                              opacity=0.6, title="Product pages vs exit rate",
                              color_discrete_map={"No purchase": "#94a3b8", "Purchase": "#16a34a"}))
    q = pd.qcut(d["ExitRates"], 5, duplicates="drop").astype(str)
    e.plotly_chart(px.bar(d.groupby(q, observed=True)[config.TARGET].mean().reset_index(), x="ExitRates", y=config.TARGET,
                          title="Conversion by ExitRates quintile"))

    # Segment predicted-vs-actual & calibration on held-out test set
    st.subheader("Segment model performance & calibration (held-out test set)")
    if len(ds) >= 20 and ds[config.TARGET].nunique() == 2:
        sc = st.columns(4)
        sc[0].metric("Actual conversion", f"{ds[config.TARGET].mean():.1%}")
        sc[1].metric("Mean predicted prob", f"{ds['proba'].mean():.1%}")
        sc[2].metric("Segment PR-AUC", f"{average_precision_score(ds[config.TARGET], ds['proba']):.3f}")
        sc[3].metric("Segment Brier", f"{brier_score_loss(ds[config.TARGET], ds['proba']):.4f}")

        n_bins = min(8, max(3, len(ds) // 30))
        prob_true, prob_pred = calibration_curve(ds[config.TARGET], ds["proba"], n_bins=n_bins, strategy="quantile")
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode="lines+markers", name="Segment calibration"))
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "grey"}, name="Perfect calibration"))
        fig_cal.update_layout(title="Predicted vs observed conversion (segment calibration)",
                              xaxis_title="Mean predicted probability", yaxis_title="Observed purchase rate")
        st.plotly_chart(fig_cal)
    else:
        st.info("Select a broader segment (at least 20 test sessions with both classes) to view calibration.")

    seg_path = config.REPORT_DIR / "segment_performance.csv"
    if seg_path.exists():
        with st.expander("Precomputed segment audit table (n >= 30)"):
            st.dataframe(get_report("segment_performance.csv").round(4), hide_index=True)
