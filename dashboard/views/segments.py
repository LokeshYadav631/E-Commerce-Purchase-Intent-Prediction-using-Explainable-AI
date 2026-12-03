"""Customer behaviour: filters, funnel, seasonality heatmap, engagement drivers, segment calibration."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss

from dashboard import ui
from dashboard.helpers import get_report
from src import config

T = config.TARGET


def _filters(df: pd.DataFrame) -> tuple[list, list, str]:
    with st.container(border=True):
        f1, f2, f3 = st.columns([3, 2, 1])
        months = [m for m in ui.MONTH_ORDER if m in df.Month.unique()]
        sel_m = f1.multiselect("Month", months, default=months)
        vts = sorted(df.VisitorType.unique())
        sel_v = f2.multiselect("Visitor type", vts, default=vts, format_func=lambda v: ui.VISITOR_NAMES.get(v, v))
        wk = f3.selectbox("Day type", ["All days", "Weekend", "Weekday"])
    return sel_m, sel_v, wk


def render(df: pd.DataFrame, scored: pd.DataFrame) -> None:
    ui.page_header("Analytics", "Customer behaviour", "How browsing depth, exits, season and visitor type relate to buying.")
    months, vts, wk = _filters(df)
    d = df[df.Month.isin(months) & df.VisitorType.isin(vts)]
    ds = scored[scored.Month.isin(months) & scored.VisitorType.isin(vts)]
    if wk != "All days":
        flag = 1 if wk == "Weekend" else 0
        d, ds = d[d.Weekend == flag], ds[ds.Weekend == flag]
    if d.empty:
        st.warning("No sessions match the filters.", icon=":material/filter_alt_off:")
        st.stop()

    k = st.columns(4)
    k[0].metric(":material/groups: Sessions", f"{len(d):,}", border=True)
    k[1].metric(
        ":material/shopping_cart: Conversion rate",
        f"{d[T].mean():.1%}",
        delta=(f"{(d[T].mean() - df[T].mean()) * 100:+.1f} pts vs all" if len(d) < len(df) else None),
        border=True,
    )
    k[2].metric(":material/inventory_2: Avg product pages", f"{d.ProductRelated.mean():.1f}", border=True)
    k[3].metric(":material/logout: Avg exit rate", f"{d.ExitRates.mean():.3f}", border=True)

    a, b = st.columns(2)
    with a, st.container(border=True):
        stages = ["All sessions", "Viewed 10+ product pages", "Reached a revenue page", "Purchased"]
        vals = [len(d), int((d.ProductRelated >= 10).sum()), int((d.PageValues > 0).sum()), int(d[T].sum())]
        fig = go.Figure(
            go.Funnel(
                y=stages,
                x=vals,
                textinfo="value+percent initial",
                marker={"color": ui.FUNNEL_BLUE[:4]},
                textfont={"color": "white"},
                connector={"fillcolor": "#eef2f7", "line": {"color": "#eef2f7"}},
            )
        )
        fig.update_layout(title="Session conversion funnel")
        ui.chart(fig, height=360)
        st.caption("Biggest drop: reaching a revenue page. Every buyer touched one; most browsers never do.")

    with b, st.container(border=True):
        cols_m = [m for m in ui.MONTH_ORDER if m in months]
        grp = d.assign(Visitor=d.VisitorType.map(ui.VISITOR_NAMES)).groupby(["Visitor", "Month"])[T]
        h = grp.mean().unstack().reindex(columns=cols_m)
        h = h.where(grp.size().unstack().reindex(columns=cols_m) >= 30)  # hide cells with < 30 sessions
        fig = go.Figure(
            go.Heatmap(
                z=h.values,
                x=h.columns,
                y=h.index,
                colorscale=ui.SEQ_BLUE,
                xgap=2,
                ygap=2,
                text=[[f"{v:.0%}" if pd.notna(v) else "" for v in row] for row in h.values],
                texttemplate="%{text}",
                hovertemplate="%{y}, %{x}: %{z:.1%}<extra></extra>",
                colorbar={"title": "Conv.", "tickformat": ".0%", "thickness": 10},
            )
        )
        fig.update_layout(title="Conversion rate by month and visitor type")
        ui.chart(fig, height=360)
        st.caption(
            "November is the peak month; returning visitors convert more often than new ones. Blank cells have < 30 sessions."
        )

    c, e = st.columns(2)
    with c, st.container(border=True):
        bins = pd.cut(
            d["ProductRelated"], [-1, 5, 10, 20, 40, 80, 10_000], labels=["0-5", "6-10", "11-20", "21-40", "41-80", "80+"]
        )
        g = d.groupby(bins, observed=True)[T].agg(["mean", "size"]).reset_index()
        fig = px.bar(
            g,
            x="ProductRelated",
            y="mean",
            text=g["mean"].map("{:.0%}".format),
            custom_data=["size"],
            color_discrete_sequence=[ui.BLUE],
        )
        fig.update_traces(
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x} product pages<br>Conversion %{y:.1%}<br>Sessions %{customdata[0]:,}<extra></extra>",
        )
        fig.update_layout(
            title="Conversion rises with browsing depth",
            xaxis_title="Product pages viewed",
            yaxis={"tickformat": ".0%", "title": ""},
        )
        ui.chart(ui.style_bars(fig), height=340)

    with e, st.container(border=True):
        q = pd.qcut(d["ExitRates"], 5, labels=["Lowest", "Low", "Middle", "High", "Highest"], duplicates="drop")
        g = d.groupby(q, observed=True)[T].mean().reset_index()
        fig = px.bar(g, x="ExitRates", y=T, text=g[T].map("{:.0%}".format), color_discrete_sequence=[ui.BLUE])
        fig.update_traces(textposition="outside", cliponaxis=False, hovertemplate="%{x} exit rate: %{y:.1%}<extra></extra>")
        fig.update_layout(
            title="High exit rates kill conversion", xaxis_title="Exit-rate quintile", yaxis={"tickformat": ".0%", "title": ""}
        )
        ui.chart(ui.style_bars(fig), height=340)

    with st.container(border=True):
        d2 = d.assign(Outcome=d[T].map({0: "No purchase", 1: "Purchase"})).sample(min(3000, len(d)), random_state=1)
        fig = px.scatter(
            d2,
            x="ProductRelated",
            y="ExitRates",
            color="Outcome",
            opacity=0.55,
            color_discrete_map=ui.OUTCOME_COLORS,
            log_x=True,
            category_orders={"Outcome": ["Purchase", "No purchase"]},
            labels={"ProductRelated": "Product pages viewed (log scale)", "ExitRates": "Exit rate"},
        )
        fig.update_traces(marker={"size": 8, "line": {"width": 1, "color": "white"}})
        fig.update_layout(title="Buyers browse deeper and exit less (sample of sessions)")
        ui.chart(fig, height=380)

    with st.expander("Model accuracy for this segment (held-out test set)", icon=":material/fact_check:"):
        if len(ds) >= 20 and ds[T].nunique() == 2:
            sc = st.columns(4)
            sc[0].metric("Actual conversion", f"{ds[T].mean():.1%}", border=True)
            sc[1].metric("Mean predicted probability", f"{ds['proba'].mean():.1%}", border=True)
            sc[2].metric("Segment PR-AUC", f"{average_precision_score(ds[T], ds['proba']):.3f}", border=True)
            sc[3].metric("Segment Brier", f"{brier_score_loss(ds[T], ds['proba']):.4f}", border=True)
            n_bins = min(8, max(3, len(ds) // 30))
            pt, pp = calibration_curve(ds[T], ds["proba"], n_bins=n_bins, strategy="quantile")
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=pp, y=pt, mode="lines+markers", name="This segment", line={"color": ui.BLUE, "width": 2}, marker={"size": 8}
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Perfect calibration",
                    line={"dash": "dash", "color": ui.MUTED, "width": 2},
                )
            )
            fig.update_layout(
                title="Predicted vs observed purchase rate",
                xaxis_title="Predicted probability",
                yaxis_title="Observed purchase rate",
            )
            ui.chart(fig, height=340)
        else:
            st.info("Select a broader segment (at least 20 test sessions with both outcomes) to view calibration.")
        if (config.REPORT_DIR / "segment_performance.csv").exists():
            st.dataframe(get_report("segment_performance.csv").round(4), hide_index=True)
