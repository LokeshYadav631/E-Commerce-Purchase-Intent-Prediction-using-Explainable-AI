# Dashboard Tour

Run it with `streamlit run dashboard/app.py` (after `python run_pipeline.py` has produced the artifacts).
The dashboard only **reads** saved models and reports - it never retrains. Pages are grouped in the sidebar
(Analytics, Prediction, Model, Business); the sidebar footer shows the active model, threshold, training date
and whether the FastAPI service is online.

## Analytics

### 1. Overview
Headline KPIs (sessions, conversion rate, recall, ROC-AUC, PR-AUC, Brier score), why accuracy is misleading at a
15.7% conversion rate, a dot-plot ranking of all models by cross-validated PR-AUC (selected model in blue), the
full vs early-session model comparison, and a five-step "how the system works" strip.

![Overview](screenshots/01_overview.png)

### 2. Customer behaviour
Filter by month, visitor type and weekday/weekend. Shows the conversion funnel (all sessions -> 10+ product
pages -> revenue page -> purchase), a month x visitor-type conversion heatmap (cells with fewer than 30 sessions
are hidden), conversion by browsing depth and by exit-rate fifth, a buyers-vs-non-buyers scatter, and a
segment-level calibration check.

![Customer behaviour](screenshots/02_customer_behaviour.png)

## Prediction

### 3. Live prediction
Pick a scenario (Typical visitor, Window shopper, Cart abandoner, Ready buyer) or edit the inputs, which are grouped
into Browsing, Engagement quality and Visit context. The right panel updates instantly: a probability gauge with the
decision threshold marked, a plain-English verdict, confidence, the early-session model's score for comparison,
the SHAP "why this score" chart (blue raises, red lowers), and below it the smallest realistic change that would
flip the decision (counterfactual).

![Live prediction](screenshots/03_live_prediction.png)

### 4. Potential buyers
Held-out sessions ranked by purchase probability with progress bars, a priority tag, a suggested next action
(e.g. exit-intent offer, cart reminder) and the known actual outcome. KPIs show precision, recall and lift of the
current list; the list downloads as CSV.

![Potential buyers](screenshots/04_potential_buyers.png)

### 5. Batch scoring & drift
Upload a CSV of raw sessions to score them all (sample input file provided) and download the result. The drift tab
computes the Population Stability Index per feature against the training data, with 0.10 (watch) and 0.25
(retrain) guide lines.

![Batch scoring and drift monitoring](screenshots/05_batch_scoring_drift.png)

## Model

### 6. Performance & ROI
Enter margin per order, cost per nudge and nudge success share; the simulator draws expected profit against the
decision threshold, marks the best point, and compares it with nudging everyone. Tabs hold the ROC/PR curves,
confusion matrix, calibration, lift and gains, threshold sensitivity and the session-progress simulation; tables
show the selected model's metrics at three thresholds, the PageValues leakage check, and all 12 models.

![Performance and ROI](screenshots/06_performance_roi.png)

### 7. Explainability
Global importance from SHAP and from permutation side by side, one explained example of each outcome
(correct buyer, correct non-buyer, false alarm, missed buyer), the SHAP beeswarm/dependence/interaction plots and a
LIME example, trust metrics (SHAP-permutation agreement, LIME stability, LIME-SHAP agreement), and the model card.

![Explainability](screenshots/07_explainability.png)

## Business

### 8. Insights & actions
Six insight cards computed live from the data - revenue-page gate, browsing depth, exit rate, seasonality,
new vs returning visitors, and top-15% targeting - each with a recommended action, plus the two-stage
(early-session -> full model) scoring plan.

![Insights and actions](screenshots/08_insights_actions.png)
