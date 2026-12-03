# Dashboard Tour (`docs/dashboard_tour.md`)

Launch the dashboard locally with:
```cmd
streamlit run dashboard/app.py
```

Each of the 8 modular pages lives under `dashboard/views/` and reads only the precomputed artifacts in `models/` and `reports/`.

## 1. Overview (`dashboard/views/overview.py`)
Displays headline KPIs (sessions analysed, conversion rate, held-out test ROC-AUC, PR-AUC, recall, and calibrated Brier score), explains why accuracy alone is misleading on 15.7% positive rate data, and compares all 11 models/baselines on 5x3 repeated CV alongside the Full vs Early-Session comparison.

![Overview](screenshots/01_overview.png)

## 2. Behaviour Analytics & Segments (`dashboard/views/segments.py`)
Interactive filters for `Month`, `VisitorType`, `TrafficType`, and `Weekend`/`Weekday`, showing conversion rates, session conversion funnel, `ProductRelated` vs `ExitRates` scatter, `ExitRates` quintiles, and a live **segment calibration & predicted-vs-actual** plot on the held-out test set.

![Behaviour analytics and segments](screenshots/02_segments.png)

## 3. Live Prediction (`dashboard/views/live_predict.py`)
Interactive session scorer with example-session loader (`Typical session`, `Example: likely buyer`, `Example: likely non-buyer`), input validation warnings, decision threshold slider, calibrated probability gauge, SHAP local bar chart, and **actionable counterfactual suggestions** ("What would change the outcome?").

![Live prediction](screenshots/03_live_prediction.png)

## 4. Batch Scoring & Monitoring (`dashboard/views/batch_monitoring.py`)
Two operational tabs:
- **Batch scoring**: upload any CSV with the 17 raw session columns, validate schema, score all rows, preview ranked probabilities, and download `scored_sessions.csv`.
- **Model monitoring (PSI drift)**: compute Population Stability Index across key behavioural features against `reports/background_sample.csv` and display automated drift alerts (`< 0.10` stable, `0.10-0.25` moderate, `>= 0.25` significant drift).

![Batch scoring and monitoring](screenshots/04_batch_monitoring.png)

## 5. Potential Buyers (`dashboard/views/batch_monitoring.py`)
Filters the held-out test set by minimum calibrated probability to inspect flagged sessions, actual buyer hit rate, and share of total buyers captured.

![Potential buyers](screenshots/05_potential_buyers.png)

## 6. Model Performance & Simulator (`dashboard/views/performance.py`)
Displays the full comparison table, ROC/PR and calibration reliability figures, an interactive **Business Simulator** (sliders for order margin, intervention cost, and incremental nudge success rate) comparing optimal threshold profit against **Target everyone** and **Target no one**, plus `PageValues` ablation, cumulative gains/lift, threshold sensitivity heatmap, and session-progress simulation charts.

![Model performance and simulator](screenshots/06_performance_simulator.png)

## 7. Explainability (`dashboard/views/explainability.py`)
Shows permutation importance, SHAP beeswarm, SHAP bar, top-5 SHAP dependence plots, top-pair SHAP interaction plot, worked local TP/TN/FP/FN explanations with plain-English summaries, LIME vs SHAP rank agreement & multi-seed stability, and the embedded `MODEL_CARD.md`.

![Explainability](screenshots/07_explainability.png)

## 8. Business Insights (`dashboard/views/insights.py`)
Dynamically computes conversion numbers from the dataset and pipeline outputs to summarize actionable marketing, funnel, seasonality, and dual-stage deployment recommendations.

![Business insights](screenshots/08_business_insights.png)
