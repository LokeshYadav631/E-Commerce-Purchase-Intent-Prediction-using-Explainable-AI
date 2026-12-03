# 10-Slide Presentation Outline (`PRESENTATION_OUTLINE.md`)

1. **Slide 1 — Title & Business Problem**
   - *Figure*: `reports/figures/eda_01_class_balance.png`
   - *Speaker notes*: Only 15.7% of e-commerce sessions convert, so predicting "no purchase" gives 84.3% accuracy while capturing zero revenue. We frame purchase-intent prediction as calibrated probability ranking paired with cost-aware intervention targeting.

2. **Slide 2 — Data Hygiene & Statistical Signals**
   - *Figure*: `reports/figures/eda_04_buyers_vs_nonbuyers.png`
   - *Speaker notes*: Across 12,000 sessions (0 missing, 0 duplicates), Mann-Whitney U and Chi-square tests with BH-FDR correction show `PageValues`, `ProductRelated`, `ExitRates`, `BounceRates`, `Month`, and `VisitorType` drive conversion. Conversely, `Weekend` and `SpecialDay` have no statistically significant effect.

3. **Slide 3 — The `PageValues = 0` Discovery & Temporal Seasonality**
   - *Figure*: `reports/figures/eda_08_pagevalues_investigation.png` (pair with `reports/figures/eda_10_temporal_month.png`)
   - *Speaker notes*: Zero out of 6,612 sessions with `PageValues = 0` converted, while conversion climbs to 84.1% above `PageValues > 60`. Because `PageValues` is zero before a visitor reaches checkout, relying on it blindly creates severe early-session deployment risk.

4. **Slide 4 — Leak-Free Feature Engineering & Ablation**
   - *Figure*: `reports/figures/eda_09_vif_multicollinearity.png`
   - *Speaker notes*: Pruning `Weekend` and `SpecialDay` and adding interaction terms (`ProductExitInteraction`, `PageValueXProducts`, `ValuePerExit`) improved training CV PR-AUC across all models. Candidate fold target-encoding and cyclical month encodings were rejected because they failed to improve CV.

5. **Slide 5 — Model Comparison & Statistical Selection**
   - *Figure*: `reports/figures/model_01_roc_pr.png`
   - *Speaker notes*: On 5x3 repeated stratified CV across 12 models (Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost, baselines and ensembles), Optuna-tuned `CatBoost` (native categoricals) reached `0.8500` CV PR-AUC and `0.8643` test PR-AUC. Neither Soft Voting nor Stacking outperformed `CatBoost` significantly under the corrected resampled t-test, so we selected the simpler model.

6. **Slide 6 — Probability Calibration & Business Profit Optimization**
   - *Figure*: `reports/figures/model_05_calibration.png` (pair with `reports/figures/eval_02_threshold_sensitivity.png`)
   - *Speaker notes*: Class weighting distorts raw probabilities; 5-fold isotonic calibration reduced OOF Brier score from `0.0758` to `0.0513` and ECE from `0.0848` to `0.0039`. Optimizing expected profit on calibrated OOF predictions selects threshold `0.16`, capturing 93.6% of buyers on the test set.

7. **Slide 7 — Lift, Gains & Dual-Stage Session-Progress Simulation**
   - *Figure*: `reports/figures/eval_01_lift_gains.png` (pair with `reports/figures/eval_03_session_progress.png`)
   - *Speaker notes*: Targeting the top 15% of ranked sessions captures 76.7% of buyers at 80.3% precision (5.11x lift). In our 25%–50% session-progress simulation (`PageValues = 0`), the Full Model collapses to `0.50` ROC-AUC while our companion Early-Session Model achieves `0.83–0.84` ROC-AUC.

8. **Slide 8 — Segment Audit & Error Analysis**
   - *Figure*: `reports/figures/eval_04_segments.png`
   - *Speaker notes*: Model performance is consistent across core segments, with smaller segments (`Month=Aug`, `Region=9`, `TrafficType=12/9`) flagged for monitoring. False positives resemble late-funnel cart abandoners (`PageValues` mean `33.6`, high `ExitRates`), making them ideal targets for exit-intent nudges.

9. **Slide 9 — Explainable AI: Global SHAP, Local Cases & Counterfactuals**
   - *Figure*: `reports/figures/xai_01_shap_beeswarm.png` (pair with `reports/figures/xai_06_shap_interaction_top_pair.png`)
   - *Speaker notes*: SHAP global importances align strongly with Permutation Importance (Spearman `rho = 0.911`), and LIME local explanations agree well with SHAP on buyers (`rho = 0.685`). Actionable counterfactuals show the minimal shift in `PageValues`, `ProductRelated`, or `ExitRates` needed to flip a non-buyer across the threshold.

10. **Slide 10 — Production Architecture, Dashboard & Responsible Use**
    - *Figure*: `docs/screenshots/01_overview.png` (and `docs/screenshots/03_live_prediction.png`)
    - *Speaker notes*: Everything ships inside a reproducible scikit-learn `Pipeline` behind a FastAPI service, redesigned 8-page Streamlit dashboard (grouped navigation, KPI cards, live scorer with scenarios) with PSI drift monitoring, Docker + docker-compose, MLflow model registry, GitHub Actions CI (lint, format, tests, Docker build), and 25 automated pytest checks. Predictions use anonymous behavioural signals only and must never drive individualized pricing or eligibility.
