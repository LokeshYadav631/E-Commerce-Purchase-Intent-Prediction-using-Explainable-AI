# Requirements Checklist

**Project:** E-Commerce Purchase Intent Prediction using Explainable AI
**Checked against:** (A) the 9 project instructions and expected outcome, and (B) the PRD `Purchase_Intent_XAI_PRD` (v1.0).
**Status:** every instruction is met. PRD gaps found on 2026-12-04 were fixed (marked **[added]**). Two items are partly met by design; they are listed at the end with the reason.

---

## A. The 9 project instructions

| # | Instruction | Status | Where it is satisfied |
|---|---|---|---|
| 1 | **Data Collection**: browsing/session data incl. page views, session duration, bounce rate, traffic source, purchase history | Met | `dataset/ecommerce_sessions.csv` (12,000 sessions) + `dataset/data_dictionary.csv`. Page views = `Administrative`, `Informational`, `ProductRelated`; durations = `*_Duration`; `BounceRates`, `ExitRates`, `PageValues`; traffic source = `TrafficType`; purchase history proxy = `VisitorType` (Returning vs New); target = `Converted`. Loaded and schema-validated by `src/data.py: load_data()` (fails loudly if missing/malformed). |
| 2 | **Data Preprocessing**: clean, missing values, duplicates, encode categoricals, prepare features | Met | `src/data.py: clean_data()` (duplicates removed, dtypes fixed); `reports/data_quality.json` (0 duplicates, 0 missing, rare categories); `src/preprocessing.py` single `ColumnTransformer` inside a `Pipeline`: median/most-frequent imputation, `log1p` + scaling for skewed counts/durations, one-hot encoding with `handle_unknown="ignore"`. The int-coded IDs (`OperatingSystems`, `Browser`, `Region`, `TrafficType`) are treated as categories, not numbers. All transforms are fitted inside each CV fold (no leakage; tested in `tests/test_pipeline.py`). |
| 3 | **EDA** in Python: browsing patterns, purchasing behaviour, conversion rates, purchase factors | Met | `src/eda.py: run_eda()` -> 10 figures in `reports/figures/eda_*.png`, plus statistical tests with FDR correction (`reports/eda_statistical_tests.csv`), VIF (`reports/multicollinearity_vif.csv`), monthly analysis, PageValues investigation, `reports/eda_summary.json`. **[added]** interactive Plotly chart (`reports/figures/eda_interactive_month_visitor.html`) and an EDA section in `notebooks/01_walkthrough.ipynb` with a one-line takeaway under every chart. |
| 4 | **Feature Engineering**: important behavioural features + new variables | Met | `src/features.py: add_features()` creates 12 features (TotalPages, TotalDuration, AvgTimePerPage, ProductPageShare, ProductTimeShare, AvgTimePerProductPage, ExitBounceGap, HasPageValue, IsReturning, ProductExitInteraction, PageValueXProducts, ValuePerExit). Selection by CV ablation (`reports/feature_ablation.csv`) and importance via 3 lenses: model-native (`native_importance.csv`), permutation (`permutation_importance.csv`), SHAP (`shap_global_importance.csv`). Weekend and SpecialDay pruned (not significant, no CV gain). |
| 5 | **Model Development**: train and compare LR, Random Forest, XGBoost | Met (exceeded) | `src/train.py: build_candidate_pipelines()` trains **12** models: Logistic Regression, **Decision Tree [added]**, Random Forest, XGBoost, LightGBM, CatBoost, HistGradientBoosting, MLP, 2 baselines, Soft Voting, Stacking. Optuna tuning for the boosted models, imbalance study (none vs class weights vs SMOTE in-fold: `reports/imbalance_study.csv`). |
| 6 | **Model Evaluation**: accuracy, precision, recall, F1, ROC-AUC; select best | Met | `reports/model_comparison.csv` has CV mean/std **and** test values for accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier, log-loss. Selection uses PR-AUC + a corrected resampled t-test (`reports/model_pairwise_tests.csv`). Best = **CatBoost** (isotonic-calibrated). Test @ profit threshold 0.16: ROC-AUC 0.9728, PR-AUC 0.8650, recall 0.9363, precision 0.6128, F1 0.7408, accuracy 0.8971. Bootstrap CIs in `reports/test_metrics_ci.csv`; confusion matrix in `reports/figures/model_02_confusion.png`. |
| 7 | **Explainable AI**: SHAP or LIME for individual predictions + key factors | Met (both) | `src/explain.py`: SHAP global (beeswarm, bar, dependence, interaction plots), SHAP local for any session, LIME local as an independent check, LIME-vs-SHAP agreement and LIME seed stability (`reports/xai_consistency_and_lime.json`), counterfactual "what would change the outcome". `MODEL_CARD.md` covers intended use and limits. |
| 8 | **Interactive Dashboard** (Streamlit or Power BI): behaviour, purchase probabilities, predictions, feature importance | Met | `streamlit run dashboard/app.py` - 8 pages in 4 groups: Overview, Customer behaviour (funnel, month x visitor heatmap), Live prediction (scenario presets, probability gauge, SHAP drivers, counterfactuals), Potential buyers (ranked list + suggested action + CSV export), Batch scoring & drift (PSI), Performance & ROI (profit simulator), Explainability (SHAP + LIME), Insights & actions. Shared theme in `dashboard/ui.py`, Plotly charts, Streamlit caching, never retrains. Tour + screenshots: `docs/dashboard_tour.md`. Power BI option: `docs/powerbi.md`. |
| 9 | **Business Insights & Recommendations** | Met | Dashboard "Business insights" and "Potential buyers" pages; `REPORT.md` §9 (dual-stage scoring, target top 15% of sessions = 76.7% of buyers at 80.3% precision, nudge late-funnel cart abandoners, seasonal + new-visitor campaigns); profit-based threshold (`src/threshold.py`). |
| - | **Expected outcome**: explainable ML system that predicts intent, explains results, supports decisions | Met | Saved pipeline `models/best_model.joblib` -> FastAPI (`api/main.py`) + Streamlit dashboard, every prediction returned with its top contributing features. |

---

## B. PRD functional requirements

| PRD section | Requirement | Status |
|---|---|---|
| 4.1 Data ingestion & config | Typed loader with logging and explicit errors; single config; fixed seed | Met - `src/data.py`, `src/config.py` (paths, seed 42, test size, target, categorical list, business assumptions) |
| 4.2 Preprocessing | ColumnTransformer in Pipeline; IDs as categories; log1p skewed; imbalance strategy; saved pipeline | Met - preprocessing is saved inside `models/best_model.joblib` so the API reuses it exactly |
| 4.3 EDA | Conversion, buyers vs non-buyers, seasonality, visitor type, correlations, >=1 Plotly chart, written takeaways | Met - Plotly chart and per-figure takeaways **[added]** |
| 4.4 Feature engineering | Justified features; importance by >=2 methods; final set documented | Met |
| 4.5 Models | Six algorithms incl. Decision Tree; stratified CV; tuning; full metric suite; value-based threshold; saved artifact | Met - Decision Tree **[added]**; threshold 0.16 chosen from expected profit, not 0.5 |
| 4.6 XAI | SHAP global + local, LIME, model card, surfaced in API and dashboard | Met |
| 4.7 FastAPI | `POST /predict` returns prediction, probability, confidence, **top contributing features**; Pydantic 422 on bad input; unknown categories handled; `GET /health`; load once at startup; request logging; `/docs` | Met - top features, lifespan startup load, request logging and unknown-category test **[added]** |
| 4.8 Streamlit | Overview, live scoring, funnel/cohort analytics, model comparison, explainability, performance | Met (8 pages, incl. funnel + cohort heatmap) |
| 4.9 Deployment & MLOps | Dockerfile(s) + compose; MLflow with signature + registered model; GitHub Actions lint + format + tests + image build; AWS-ready notes | Met - MLflow tracking + registry **[added]**, black check + Docker build/smoke-test job in CI **[added]**, `docs/aws_deployment.md` + `.env.example` **[added]**, non-root image + healthcheck **[added]** |
| 5 Code quality | Type hints, logging, explicit exceptions, PEP 8 via black + ruff, docstrings, pytest, pinned deps | Met - code formatted with black **[added]**; 25 tests |
| 11 Stretch goals | Profit curve, calibration + reliability curve, PageValues ablation, CatBoost native encoding vs one-hot, MLflow rollback, drift check | All done except a live AWS deployment |

---

## C. Partly met by design (explain these in the viva)

1. **"Purchase history" (instruction 1)**: the provided dataset has no per-customer order history, only session data. `VisitorType` (Returning/New) is the closest signal and is used as a feature (`IsReturning`). Joining real purchase history would need customer IDs, which the PRD's responsible-use rules say not to tie to predictions.
2. **Separate notebooks per phase (PRD §7 suggests 01_eda ... 04_xai)**: one executed walkthrough notebook covers all phases, and the reusable logic lives in `src/` as the PRD recommends. Same content, one file.
3. **Live AWS URL**: the PRD says no live cloud spend is required; deployment steps are documented and parameterised.

## How to verify yourself
```cmd
python run_pipeline.py            :: retrains, logs to MLflow, writes all reports
python -m pytest -q tests         :: 25 tests
python -m ruff check src api dashboard tests run_pipeline.py
python -m black --check src api dashboard tests run_pipeline.py
python scripts\check_numbers.py   :: every number in README/REPORT/MODEL_CARD matches the artifacts
streamlit run dashboard/app.py
uvicorn api.main:app --port 8000  :: then open http://localhost:8000/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
