"""Live prediction, input validation, SHAP/occlusion explanation, and counterfactuals."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.predict import PurchaseIntentModel


def render(model: PurchaseIntentModel, df: pd.DataFrame, scored: pd.DataFrame) -> None:
    st.header("Score a session in real time")
    base = model.meta["baseline_session"]
    ex_choice = st.selectbox("Start from", ["Typical session", "Example: likely buyer", "Example: likely non-buyer"])
    if ex_choice != "Typical session":
        pool = scored[scored.proba > 0.7] if "non" not in ex_choice else scored[scored.proba < 0.05]
        if pool.empty:
            pool = scored.nlargest(1, "proba") if "non" not in ex_choice else scored.nsmallest(1, "proba")
        start = pool.sample(1, random_state=3).iloc[0].to_dict()
    else:
        start = dict(base)

    c1, c2, c3 = st.columns(3)
    sess = {}
    sess["ProductRelated"] = c1.number_input("Product pages viewed", 0, max(500, int(start["ProductRelated"])), int(start["ProductRelated"]))
    sess["ProductRelated_Duration"] = c1.number_input("Product page time (s)", 0.0, max(20000.0, float(start["ProductRelated_Duration"])), float(start["ProductRelated_Duration"]))
    sess["Administrative"] = c1.number_input("Account/admin pages", 0, max(50, int(start["Administrative"])), int(start["Administrative"]))
    sess["Administrative_Duration"] = c1.number_input("Admin time (s)", 0.0, max(5000.0, float(start["Administrative_Duration"])), float(start["Administrative_Duration"]))
    sess["Informational"] = c2.number_input("Informational pages", 0, max(50, int(start["Informational"])), int(start["Informational"]))
    sess["Informational_Duration"] = c2.number_input("Informational time (s)", 0.0, max(5000.0, float(start["Informational_Duration"])), float(start["Informational_Duration"]))
    sess["BounceRates"] = c2.slider("Bounce rate", 0.0, 0.2, float(min(max(start["BounceRates"], 0.0), 0.2)), 0.001)
    sess["ExitRates"] = c2.slider("Exit rate", 0.0, 0.2, float(min(max(start["ExitRates"], 0.0), 0.2)), 0.001)
    sess["PageValues"] = c2.number_input("Page value", 0.0, max(500.0, float(start["PageValues"])), float(start["PageValues"]))
    sess["SpecialDay"] = c3.slider("Closeness to special day", 0.0, 1.0, float(start["SpecialDay"]), 0.2)
    months = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    sess["Month"] = c3.selectbox("Month", months, months.index(str(start["Month"])) if str(start["Month"]) in months else 0)
    sess["VisitorType"] = c3.selectbox("Visitor type", ["Returning_Visitor", "New_Visitor", "Other"],
                                       ["Returning_Visitor", "New_Visitor", "Other"].index(str(start["VisitorType"])))
    sess["Weekend"] = int(c3.checkbox("Weekend", bool(int(start["Weekend"]))))
    for col in ["OperatingSystems", "Browser", "Region", "TrafficType"]:
        opts = sorted(df[col].unique().tolist())
        dflt = int(float(start[col])) if int(float(start[col])) in opts else opts[0]
        sess[col] = c3.selectbox(col, opts, opts.index(dflt))

    # Input validation messages
    if sess["BounceRates"] > sess["ExitRates"]:
        st.warning("Validation note: Bounce rate typically cannot exceed Exit rate in Google Analytics telemetry.")
    if sess["ProductRelated"] == 0 and sess["ProductRelated_Duration"] > 0:
        st.warning("Validation note: Product page time > 0 with 0 product pages viewed; check session logs.")

    th = st.slider("Decision threshold", 0.05, 0.95, float(round(model.threshold, 2)), 0.01,
                   help="Default = the value-optimal threshold chosen on calibrated training OOF.")
    res = model.predict(sess, threshold=th)

    g = go.Figure(go.Indicator(
        mode="gauge+number", value=res["probability"] * 100, number={"suffix": "%"},
        title={"text": "Calibrated purchase probability"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#16a34a" if res["will_buy"] else "#64748b"},
               "threshold": {"line": {"color": "red", "width": 3}, "value": th * 100}},
    ))
    left, right = st.columns([1, 2])
    left.plotly_chart(g)
    left.success("Likely buyer – consider a nudge" if res["will_buy"] else "Unlikely to buy at this threshold")
    left.caption(f"Confidence: **{res['confidence']}** (distance from threshold {th:.2f})")

    ct = res["contributions"].copy()
    ct["direction"] = ct["contribution"].apply(lambda v: "↑ toward purchase" if v > 0 else "↓ away from purchase")
    right.plotly_chart(px.bar(
        ct.iloc[::-1], x="contribution", y="feature", orientation="h", color="direction",
        color_discrete_map={"↑ toward purchase": "#16a34a", "↓ away from purchase": "#dc2626"},
        title=f"Why this score? ({res['explanation_method']})",
    ))

    # Counterfactual explanation
    st.subheader("What would change the outcome? (Counterfactuals)")
    if res["will_buy"]:
        st.info("This session already meets or exceeds the decision threshold.")
    else:
        cf = model.counterfactual(sess, threshold=th)
        if cf["achievable"] and cf["changes"]:
            st.success(f"Smallest actionable shift raises predicted probability from **{cf['original_probability']:.1%}** to **{cf['new_probability']:.1%}** (above {th:.0%}):")
            st.dataframe(pd.DataFrame(cf["changes"]), hide_index=True)
            st.caption(f"Fixed (non-actionable) attributes held constant: {', '.join(cf['fixed_features'])}")
        else:
            st.warning("No single or 2-feature realistic nudge in the search grid crossed the threshold; best candidate reached "
                       f"{cf['new_probability']:.1%}.")
