"""Potential buyers list (with recommended actions), batch CSV scoring, and PSI drift monitoring."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import ui
from dashboard.helpers import psi_table, validate_batch_df
from src import config
from src.predict import PurchaseIntentModel

T = config.TARGET


def _action(row: pd.Series) -> str:
    """Rule-of-thumb next best action for a flagged session."""
    if row["proba"] >= 0.8:
        return "Let it convert - no discount needed"
    if row["ExitRates"] >= 0.04:
        return "Exit-intent offer (free shipping)"
    if row["PageValues"] > 0:
        return "Cart reminder / checkout nudge"
    return "Recommend similar products"


def render_potential_buyers(model: PurchaseIntentModel, scored: pd.DataFrame) -> None:
    ui.page_header(
        "Prediction",
        "Potential buyers",
        "Held-out sessions ranked by purchase probability, with a suggested next action for each.",
    )
    with st.container(border=True):
        a, b = st.columns([3, 2])
        lo = a.slider("Minimum purchase probability", 0.0, 1.0, float(round(model.threshold, 2)), 0.01)
        vts = sorted(scored.VisitorType.unique())
        sel_v = b.multiselect("Visitor type", vts, default=vts, format_func=lambda v: ui.VISITOR_NAMES.get(v, v))
    pool = scored[scored.VisitorType.isin(sel_v)]
    sel = pool[pool.proba >= lo].sort_values("proba", ascending=False).copy()

    k = st.columns(4)
    k[0].metric(
        ":material/flag: Sessions flagged",
        f"{len(sel):,}",
        delta=f"{len(sel) / max(len(pool), 1):.0%} of sessions",
        delta_color="off",
        border=True,
    )
    k[1].metric(
        ":material/verified: Actually bought",
        f"{sel[T].mean():.0%}" if len(sel) else "-",
        border=True,
        help="Precision: share of flagged sessions that really purchased.",
    )
    k[2].metric(
        ":material/target: Buyers captured",
        f"{sel[T].sum() / max(pool[T].sum(), 1):.0%}",
        border=True,
        help="Recall: share of all buyers that are on this list.",
    )
    k[3].metric(
        ":material/trending_up: Lift vs random",
        f"{(sel[T].mean() / max(pool[T].mean(), 1e-9)):.1f}x" if len(sel) else "-",
        border=True,
    )

    if sel.empty:
        st.info("No sessions above this probability.")
        return
    sel["Priority"] = np.where(sel.proba >= 0.8, "High", np.where(sel.proba >= 0.5, "Medium", "Watch"))
    sel["Suggested action"] = sel.apply(_action, axis=1)
    sel["Visitor"] = sel.VisitorType.map(ui.VISITOR_NAMES)
    sel["Outcome"] = sel[T].map({1: "Bought", 0: "Did not buy"})
    view = sel[
        [
            "proba",
            "Priority",
            "Suggested action",
            "ProductRelated",
            "ProductRelated_Duration",
            "PageValues",
            "ExitRates",
            "Visitor",
            "Month",
            "Outcome",
        ]
    ]
    with st.container(border=True):
        st.dataframe(
            view,
            hide_index=True,
            height=440,
            column_config={
                "proba": st.column_config.ProgressColumn("Purchase probability", format="percent", min_value=0, max_value=1),
                "ProductRelated": st.column_config.NumberColumn("Product pages"),
                "ProductRelated_Duration": st.column_config.NumberColumn("Product time (s)", format="%.0f"),
                "PageValues": st.column_config.NumberColumn("Page value", format="%.1f"),
                "ExitRates": st.column_config.NumberColumn("Exit rate", format="%.3f"),
                "Outcome": st.column_config.TextColumn("Actual outcome", help="Known because this is the held-out test set."),
            },
        )
        st.download_button(
            ":material/download: Download this list (CSV)",
            view.to_csv(index=False).encode("utf-8"),
            file_name="potential_buyers.csv",
            mime="text/csv",
        )

    with st.container(border=True):
        g = sel.groupby("Suggested action").size().reset_index(name="sessions").sort_values("sessions")
        fig = px.bar(g, x="sessions", y="Suggested action", orientation="h", text="sessions", color_discrete_sequence=[ui.BLUE])
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(title="Flagged sessions by suggested action", xaxis_title="Sessions", yaxis_title="")
        ui.chart(ui.style_bars(fig), height=260)


def render_batch_and_monitoring(model: PurchaseIntentModel, scored: pd.DataFrame) -> None:
    ui.page_header(
        "Prediction",
        "Batch scoring & drift monitoring",
        "Score a whole CSV of sessions, and check whether new data still looks like the training data.",
    )
    tab_batch, tab_psi = st.tabs([":material/upload_file: Batch scoring", ":material/sensors: Drift monitoring (PSI)"])

    bg_path = config.REPORT_DIR / "background_sample.csv"
    ref_df = pd.read_csv(bg_path) if bg_path.exists() else scored[config.RAW_FEATURE_COLS]
    uploaded_df = None

    with tab_batch:
        with st.container(border=True):
            st.markdown("Upload a CSV with the **17 raw session columns** (`Administrative` ... `Weekend`).")
            up = st.file_uploader("Session CSV", type=["csv"], label_visibility="collapsed")
            st.download_button(
                ":material/download: Sample input file (50 rows)",
                scored[config.RAW_FEATURE_COLS].head(50).to_csv(index=False).encode("utf-8"),
                file_name="sample_sessions_input.csv",
                mime="text/csv",
            )
        if up is not None:
            try:
                raw_up = pd.read_csv(up)
            except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
                st.error(f"Could not read CSV: {exc}")
                return
            ok, missing = validate_batch_df(raw_up)
            if not ok:
                st.error(f"The CSV is missing required columns: {', '.join(missing)}")
                return
            uploaded_df = raw_up
            th = st.slider("Decision threshold", 0.05, 0.95, float(round(model.threshold, 2)), 0.01)
            out = model.predict_batch(raw_up, threshold=th).sort_values("probability", ascending=False)
            c = st.columns(3)
            c[0].metric("Rows scored", f"{len(out):,}", border=True)
            c[1].metric("Likely buyers", f"{int(out['will_buy'].sum()):,}", border=True)
            c[2].metric("Mean probability", f"{out['probability'].mean():.1%}", border=True)
            st.dataframe(
                out.head(200),
                hide_index=True,
                column_config={
                    "probability": st.column_config.ProgressColumn(
                        "Purchase probability", format="percent", min_value=0, max_value=1
                    )
                },
            )
            st.download_button(
                ":material/download: Download scored CSV",
                out.to_csv(index=False).encode("utf-8"),
                file_name="scored_sessions.csv",
                mime="text/csv",
            )

    with tab_psi:
        src_choice = st.radio("Compare the training data against", ["Held-out test set", "Uploaded CSV"], horizontal=True)
        cur_df = uploaded_df if (src_choice == "Uploaded CSV" and uploaded_df is not None) else scored[config.RAW_FEATURE_COLS]
        if src_choice == "Uploaded CSV" and uploaded_df is None:
            st.info("Upload a CSV in the Batch scoring tab first - showing the held-out test set instead.")
        psi_df = psi_table(ref_df, cur_df)
        max_psi = float(psi_df["psi"].max()) if not psi_df.empty else 0.0
        if max_psi >= 0.25:
            st.error(f"Significant drift (max PSI {max_psi:.3f} >= 0.25) - consider retraining.", icon=":material/error:")
        elif max_psi >= 0.10:
            st.warning(f"Moderate shift (max PSI {max_psi:.3f}) - keep monitoring.", icon=":material/warning:")
        else:
            st.success(f"Stable - no feature drift (max PSI {max_psi:.3f} < 0.10).", icon=":material/check_circle:")
        psi_df["Feature"] = psi_df["feature"].map(ui.nice)
        psi_df["Status"] = psi_df["status"].str.split(" ").str[0]
        color_map = {"Stable": ui.STATUS["good"], "Moderate": ui.STATUS["warning"], "Significant": ui.STATUS["critical"]}
        with st.container(border=True):
            fig = px.bar(
                psi_df.sort_values("psi"),
                x="psi",
                y="Feature",
                orientation="h",
                color="Status",
                color_discrete_map=color_map,
                text=psi_df.sort_values("psi")["psi"].map("{:.3f}".format),
            )
            fig.add_vline(x=0.10, line_dash="dot", line_color=ui.TEXT_2, annotation_text="0.10 watch")
            fig.add_vline(x=0.25, line_dash="dot", line_color=ui.TEXT_2, annotation_text="0.25 retrain")
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_layout(title="Population Stability Index per feature", xaxis_title="PSI", yaxis_title="")
            ui.chart(ui.style_bars(fig), height=320)
            st.dataframe(
                psi_df[["Feature", "ref_mean", "current_mean", "psi", "status"]].rename(
                    columns={"ref_mean": "Training mean", "current_mean": "Current mean", "psi": "PSI", "status": "Status"}
                ),
                hide_index=True,
            )
