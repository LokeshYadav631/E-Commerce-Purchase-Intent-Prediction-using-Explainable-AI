"""Live prediction: scenario presets, two-panel scorer, gauge, SHAP drivers, early-session score, counterfactuals."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from dashboard.helpers import get_early_model
from src import config
from src.predict import PurchaseIntentModel

SCENARIOS = {
    "Typical visitor": "The median session in the data.",
    "Window shopper": "Browses many products but never reaches a revenue page.",
    "Cart abandoner": "Reached revenue pages, then left without buying.",
    "Ready buyer": "Deep, focused session that ended in a purchase.",
}


def _scenario_session(name: str, base: dict, scored: pd.DataFrame) -> dict:
    """Pick a real held-out session that matches the scenario (deterministic)."""
    T = config.TARGET
    pools = {
        "Window shopper": scored[(scored.PageValues == 0) & (scored.ProductRelated >= 25) & (scored[T] == 0)],
        "Cart abandoner": scored[(scored.PageValues > 0) & (scored[T] == 0) & scored.proba.between(0.25, 0.75)],
        "Ready buyer": scored[(scored.proba > 0.85) & (scored[T] == 1)],
    }
    pool = pools.get(name)
    if pool is None or pool.empty:
        return dict(base)
    return pool.sample(1, random_state=7).iloc[0].to_dict()


def _inputs(start: dict, df: pd.DataFrame, key: str) -> dict:
    s: dict = {}
    with st.container(border=True):
        st.markdown("**:material/inventory_2: Browsing**")
        a, b = st.columns(2)
        s["ProductRelated"] = a.number_input(
            "Product pages viewed", 0, max(800, int(start["ProductRelated"])), int(start["ProductRelated"]), key=f"pr_{key}"
        )
        s["ProductRelated_Duration"] = b.number_input(
            "Time on product pages (s)",
            0.0,
            max(70000.0, float(start["ProductRelated_Duration"])),
            float(start["ProductRelated_Duration"]),
            step=30.0,
            key=f"prd_{key}",
        )
        s["Administrative"] = a.number_input(
            "Account pages viewed", 0, max(50, int(start["Administrative"])), int(start["Administrative"]), key=f"ad_{key}"
        )
        s["Administrative_Duration"] = b.number_input(
            "Time on account pages (s)",
            0.0,
            max(5000.0, float(start["Administrative_Duration"])),
            float(start["Administrative_Duration"]),
            step=10.0,
            key=f"add_{key}",
        )
        s["Informational"] = a.number_input(
            "Info pages viewed", 0, max(50, int(start["Informational"])), int(start["Informational"]), key=f"in_{key}"
        )
        s["Informational_Duration"] = b.number_input(
            "Time on info pages (s)",
            0.0,
            max(5000.0, float(start["Informational_Duration"])),
            float(start["Informational_Duration"]),
            step=10.0,
            key=f"ind_{key}",
        )
    with st.container(border=True):
        st.markdown("**:material/insights: Engagement quality**")
        a, b = st.columns(2)
        s["BounceRates"] = a.slider(
            "Bounce rate", 0.0, 0.2, float(min(max(start["BounceRates"], 0.0), 0.2)), 0.001, key=f"br_{key}"
        )
        s["ExitRates"] = b.slider("Exit rate", 0.0, 0.2, float(min(max(start["ExitRates"], 0.0), 0.2)), 0.001, key=f"er_{key}")
        s["PageValues"] = a.number_input(
            "Page value",
            0.0,
            max(400.0, float(start["PageValues"])),
            float(start["PageValues"]),
            step=1.0,
            key=f"pv_{key}",
            help="Average value of pages seen before a transaction. 0 = never reached a revenue page.",
        )
    with st.container(border=True):
        st.markdown("**:material/calendar_month: Visit context**")
        a, b, c = st.columns(3)
        m = str(start["Month"])
        s["Month"] = a.selectbox("Month", ui.MONTH_ORDER, ui.MONTH_ORDER.index(m) if m in ui.MONTH_ORDER else 0, key=f"mo_{key}")
        vts = ["Returning_Visitor", "New_Visitor", "Other"]
        s["VisitorType"] = b.selectbox(
            "Visitor type", vts, vts.index(str(start["VisitorType"])), format_func=lambda v: ui.VISITOR_NAMES[v], key=f"vt_{key}"
        )
        s["SpecialDay"] = c.select_slider(
            "Closeness to special day", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], float(round(start["SpecialDay"], 1)), key=f"sd_{key}"
        )
        s["Weekend"] = int(st.toggle("Weekend visit", bool(int(start["Weekend"])), key=f"wk_{key}"))
        with st.expander("Technical details (device and traffic source)"):
            cols = st.columns(4)
            for col, name in zip(cols, ["OperatingSystems", "Browser", "Region", "TrafficType"]):
                opts = sorted(df[name].unique().tolist())
                dflt = int(float(start[name])) if int(float(start[name])) in opts else opts[0]
                s[name] = col.selectbox(ui.nice(name), opts, opts.index(dflt), key=f"{name}_{key}")
    return s


def _gauge(p: float, th: float, buy: bool) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=p * 100,
            number={"suffix": "%", "font": {"size": 44, "color": ui.TEXT}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": ui.TEXT_2, "ticksuffix": "%"},
                "bar": {"color": ui.BLUE if buy else ui.MUTED, "thickness": 0.32},
                "bgcolor": "#f3f4f6",
                "borderwidth": 0,
                "threshold": {"line": {"color": ui.TEXT, "width": 3}, "thickness": 0.9, "value": th * 100},
            },
        )
    )
    fig.update_layout(
        margin={"l": 40, "r": 40, "t": 50, "b": 10}, title={"text": "Purchase probability", "x": 0.5, "xanchor": "center"}
    )
    return fig


def _drivers(contrib: pd.DataFrame, method: str) -> go.Figure:
    c = contrib.copy().iloc[::-1]
    c["label"] = c["feature"].map(ui.nice)
    c["val"] = c["value"].map(lambda v: f"{v:,.2f}" if isinstance(v, (int, float)) else str(v))
    colors = [ui.BLUE if v > 0 else ui.RED for v in c["contribution"]]
    fig = go.Figure(
        go.Bar(
            x=c["contribution"],
            y=c["label"],
            orientation="h",
            marker_color=colors,
            customdata=c[["val"]],
            hovertemplate="<b>%{y}</b><br>value: %{customdata[0]}<br>effect: %{x:+.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color=ui.TEXT_2, line_width=1)
    fig.update_layout(
        title=f"Why this score? ({method}) - blue raises, red lowers", showlegend=False, xaxis_title="Effect on the prediction"
    )
    return ui.style_bars(fig)


def render(model: PurchaseIntentModel, df: pd.DataFrame, scored: pd.DataFrame) -> None:
    ui.page_header(
        "Prediction",
        "Score a session in real time",
        "Pick a scenario or edit the behaviour - the score and its explanation update instantly.",
    )
    scen = (
        st.segmented_control("Start from a scenario", list(SCENARIOS), default="Typical visitor", key="scenario")
        or "Typical visitor"
    )
    st.caption(SCENARIOS[scen])
    start = (
        dict(model.meta["baseline_session"])
        if scen == "Typical visitor"
        else _scenario_session(scen, model.meta["baseline_session"], scored)
    )
    key = scen.replace(" ", "_").lower()

    left, right = st.columns([5, 6], gap="large")
    with left:
        sess = _inputs(start, df, key)
        if sess["BounceRates"] > sess["ExitRates"]:
            st.warning("Bounce rate is normally not higher than exit rate in analytics data.", icon=":material/warning:")
        if sess["ProductRelated"] == 0 and sess["ProductRelated_Duration"] > 0:
            st.warning("Product-page time is above 0 but no product pages were viewed.", icon=":material/warning:")

    with right:
        th = st.slider(
            "Decision threshold",
            0.05,
            0.95,
            float(round(model.threshold, 2)),
            0.01,
            help="Default is the profit-optimal threshold learned from training data.",
        )
        res = model.predict(sess, threshold=th)
        p, buy = float(res["probability"]), bool(res["will_buy"])
        with st.container(border=True):
            ui.chart(_gauge(p, th, buy), height=250)
            ui.verdict(
                (
                    "Likely buyer - worth a nudge (e.g. free-shipping banner)"
                    if buy
                    else "Unlikely to buy at this threshold - no intervention"
                ),
                buy,
            )
            m = st.columns(3)
            m[0].metric(
                "Confidence", res["confidence"].title(), border=True, help="Distance between the probability and the threshold."
            )
            early = get_early_model()
            if early is not None:
                ep = float(early.predict_proba(pd.DataFrame([sess])[config.RAW_FEATURE_COLS])[0, 1])
                m[1].metric(
                    "Early model",
                    f"{ep:.0%}",
                    border=True,
                    help="Same session scored by the model that does not use Page value.",
                )
            m[2].metric("Threshold", f"{th:.2f}", border=True)
        with st.container(border=True):
            ui.chart(_drivers(res["contributions"], res["explanation_method"]), height=330)

    with st.container(border=True):
        st.markdown("**:material/tips_and_updates: What would change the outcome?**")
        if buy:
            st.success("This session is already above the decision threshold.", icon=":material/check_circle:")
        else:
            cf = model.counterfactual(sess, threshold=th)
            if cf["achievable"] and cf["changes"]:
                st.markdown(
                    f"The smallest realistic change lifts the probability from **{cf['original_probability']:.0%}** "
                    f"to **{cf['new_probability']:.0%}** (above {th:.0%}):"
                )
                ch = pd.DataFrame(cf["changes"])
                if "feature" in ch.columns:
                    ch["feature"] = ch["feature"].map(ui.nice)
                st.dataframe(ch.rename(columns=str.title), hide_index=True)
                st.caption("Month, visitor type, device and traffic source are held fixed - only behaviour can change.")
            else:
                st.info(
                    f"No realistic one- or two-feature change crosses the threshold; the best reaches "
                    f"{cf['new_probability']:.0%}."
                )
