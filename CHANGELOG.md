# Changelog

## Phase 0 — Audit and Repair (2026-12-03)
- **What changed & why**:
  - Fixed NaN/dtype handling in `src/features.py` so missing `Weekend` or categorical values reach `SimpleImputer` cleanly and integer-coded IDs stay clean strings.
  - Added `safe_log1p` in `src/preprocessing.py` to clip negative inputs before `log1p`.
  - Fixed small-sample background sampling guards in `src/train.py` and `src/explain.py`.
  - Updated `src/explain.py` to use SHAP for worked local examples when available and generate LIME sample explanation artifacts (`reports/sample_lime_explanation.json`, `reports/figures/xai_04_lime_sample.png`).
  - Fixed PyArrow mixed-type serialization traceback in `dashboard/app.py` (`Explainability`) and added empty-pool/max-bound guards on `Live prediction`.
  - Created `AUDIT.md`.
- **Metrics (XGBoost, unchanged before/after Phase 0)**:
  - CV PR-AUC: `0.8414` | CV ROC-AUC: `0.9667`
  - Held-out Test PR-AUC: `0.8574` | Test ROC-AUC: `0.9710` | Test Recall @ profit threshold (`0.36`): `0.9443`

## Phase 1 — Data Quality and EDA Depth (2026-12-03)
- **What changed & why**:
  - Upgraded `src/eda.py` and `run_pipeline.py` to generate `reports/data_quality.json` (missing values, duplicates, constant columns, IQR/percentile outliers, category frequencies, rare categories `<1%`), `reports/eda_statistical_tests.csv` (Chi-square + Cramér's V for categoricals; Mann-Whitney U + rank-biserial correlation for numerics; BH-FDR correction), `reports/multicollinearity_vif.csv` (VIF separating exact linear combinations from raw/non-linear features), `reports/eda_temporal_month.csv` (monthly volume + Wilson 95% CIs + Year-absence limitation), and deep `PageValues = 0` investigation (`eda_08_pagevalues_investigation.png`, `eda_09_vif_multicollinearity.png`, `eda_10_temporal_month.png`).
- **Key findings**:
  - `0` duplicates, `0` missing cells, `0` constant columns; only 2 rare categories `<1%` (`Browser 13`: 0.533%, `Browser 12`: 0.467%).
  - `PageValues == 0` accounts for `6,612 / 12,000` (55.1%) sessions with `0 / 6,612` conversions; minimum `PageValues` among all `1,886` buyers is `3.003`.
  - BH-FDR significant predictors (`p_adj < 0.05`): all 9 engagement/value numeric features (led by `PageValues` r=0.916, `ProductRelated` r=0.650, `ExitRates` r=-0.598), plus `Month` (V=0.084) and `VisitorType` (V=0.059); `Weekend`, `SpecialDay`, `Region`, `OperatingSystems`, `Browser`, `TrafficType` are not significant at FDR 0.05.
  - Model metrics unchanged (`XGBoost` CV PR-AUC `0.8414`, Test PR-AUC `0.8574`).

## Phase 2 — Feature Engineering Upgrade (2026-12-03)
- **What changed & why**:
  - Updated `src/config.py`, `src/features.py`, `src/preprocessing.py`, and `src/train.py` to evaluate feature ablations and candidate features strictly inside training CV (`reports/feature_ablation.csv`).
  - Added 3 interaction features inside `add_features()`: `ProductExitInteraction` (`ProductRelated * ExitRates`), `PageValueXProducts` (`PageValues * ProductRelated`), and `ValuePerExit` (`PageValues / (ExitRates + 0.01)`).
  - Pruned low-value noise features `Weekend` and `SpecialDay` (`LOW_VALUE_COLS`) in `build_preprocessor()`.
  - Tested and rejected `ProductDepthBin`, cyclical month (`MonthSin`/`MonthCos`), and leak-free fold target+frequency encoding (`FoldCatEncoder`) because they yielded negligible gain or hurt XGBoost CV PR-AUC (`-0.0007`).
  - Updated `PAGEVALUE_DERIVED_COLS` so the no-PageValues ablation excludes `PageValueXProducts` and `ValuePerExit` too.
- **Before / After metrics**:
  - XGBoost CV PR-AUC: `0.8414` -> `0.8462` (`+0.0048`) | CV ROC-AUC: `0.9667` -> `0.9673`
  - Random Forest CV PR-AUC: `0.8301` -> `0.8457` (`+0.0156`)
  - HistGradientBoosting CV PR-AUC: `0.8374` -> `0.8385`
  - Logistic Regression CV PR-AUC: `0.8221` -> `0.8268` (`+0.0047`; removing `log1p` dropped LR to `0.8076`)
  - Held-out test (untuned XGBoost): PR-AUC `0.8574` -> `0.8490`, F1 @ profit threshold `0.7371` -> `0.7600`

## Phase 3 — Modelling and Calibration Upgrade (2026-12-04)
- **What changed & why**:
  - Added `LightGBM`, `CatBoostNative` (native categorical handling via `cat_features`), `MLP Baseline`, `Majority Dummy`, and `Single-Feature (PageValues)` baselines, plus `Soft Voting` and `Stacking` ensembles in `src/train.py`.
  - Added Optuna hyperparameter tuning on inner 3-fold training CV (`models/best_params.json`), imbalance study comparing None vs Class Weights vs SMOTE inside `imblearn.pipeline.Pipeline` (`reports/imbalance_study.csv`), 5x3 repeated stratified CV (`reports/model_comparison.csv`), paired corrected resampled t-test + Wilcoxon tests (`reports/model_pairwise_tests.csv`), and probability calibration (`reports/calibration_comparison.csv`, `model_05_calibration.png`).
  - Trained and saved `models/early_session_model.joblib` (no `PageValues` or derived features) alongside `models/best_model.joblib`.
  - Updated `src/explain.py` and `src/predict.py` to support `CalibratedClassifierCV` and `CatBoostNative` cleanly for both SHAP and LIME.
- **Before / After metrics**:
  - Best model shifted from untuned `XGBoost` (CV PR-AUC `0.8462`, test PR-AUC `0.8490`, ROC-AUC `0.9697`) to Optuna-tuned `CatBoost` with isotonic calibration (5x3 CV PR-AUC `0.8499 +/- 0.0158`, CV ROC-AUC `0.9686`).
  - Held-out test metrics (`CatBoost + isotonic`): PR-AUC `0.8631`, ROC-AUC `0.9723`, Brier `0.0474`, LogLoss `0.1547`; at calibrated profit threshold `0.18`: Recall `0.9443`, Precision `0.6181`, F1 `0.7471`, Accuracy `0.8996`.
  - Calibration (Train OOF): Brier reduced from `0.0742` to `0.0515`, ECE reduced from `0.0819` to `0.0059`.
  - Ensembles (`Soft Voting` `0.8510`, `Stacking` `0.8512`) did not beat `CatBoost` significantly under corrected resampled t-test (`p = 0.4080` and `0.2515`), so the simpler single model was kept.
  - Early-session model (`without_PageValues`): Test ROC-AUC `0.8477`, PR-AUC `0.5617`, Brier `0.0955`.

## Phase 4 — Evaluation Upgrade (2026-12-04)
- **What changed & why**:
  - Created `src/evaluate.py` and wired `run_evaluation()` into `run_pipeline.py`.
  - Generated bootstrap 95% CIs (`reports/test_metrics_ci.csv`), precision@top-k (`reports/precision_at_k.csv`), cumulative gains and lift curves (`eval_01_lift_gains.png`), OOF-derived threshold sensitivity grid + heatmap (`reports/threshold_sensitivity.csv`, `eval_02_threshold_sensitivity.png`), early-session comparison (`reports/early_session_comparison.csv`), 25%/50%/75%/100% session-progress simulation (`reports/session_progress_sim.csv`, `eval_03_session_progress.png`), segment performance (`reports/segment_performance.csv`, `eval_04_segments.png`), and top-10 FP/FN error analysis (`reports/error_analysis.json`).
- **Key findings**:
  - Top 5% ranked sessions capture `29.18%` of all buyers (`91.67%` precision, `5.84x` lift); top 15% captures `77.19%` of buyers (`80.83%` precision).
  - At 25%–50% session progress (`PageValues=0`), Full Model collapses to `0.5000` ROC-AUC while Early-Session Model achieves `0.8318–0.8387` ROC-AUC (`0.5372–0.5429` PR-AUC).

## Phase 5 — Explainability Upgrade (2026-12-04)
- **What changed & why**:
  - Upgraded `src/explain.py` and `src/predict.py` to generate top-5 SHAP dependence plots (`xai_05_shap_dependence_top5.png`), CatBoost SHAP interaction values for the top feature pair (`xai_06_shap_interaction_top_pair.png`), local SHAP plots for TP/TN/FP/FN (`xai_07_local_*.png`), LIME vs SHAP rank agreement & multi-seed LIME stability (`reports/xai_consistency_and_lime.json`), actionable counterfactual search (`counterfactual_local`, `reports/sample_counterfactual.json`), and `MODEL_CARD.md`.
- **Key findings**:
  - SHAP vs Permutation Importance Spearman $\rho = 0.7643$ ($p = 0.000907$).
  - LIME vs SHAP local agreement Spearman $\rho = 0.8046$ (TP) and `0.7393` (FP); LIME top-5 Jaccard stability across 5 seeds = `0.6667`.

## Phase 6 — Modular Dashboard & Monitoring Upgrade (2026-12-04)
- **What changed & why**:
  - Split `dashboard/app.py` into `dashboard/helpers.py` and 7 modular view modules under `dashboard/views/` (`overview.py`, `segments.py`, `live_predict.py`, `batch_monitoring.py`, `performance.py`, `explainability.py`, `insights.py`), plus `.streamlit/config.toml` theme and `?page=` URL routing.
  - Added **Batch CSV scoring** with column validation and CSV download, **PSI feature drift monitoring**, **Segment calibration**, **Counterfactual suggestions** on Live prediction, and **Target everyone / Target no one** comparisons in the Business Simulator.
  - Added `docs/powerbi.md` and `docs/dashboard_tour.md` with rendered screenshots of all 8 pages in `docs/screenshots/`.
- **Verification**:
  - `AppTest` verified all 8 pages, example-session selectors, and zero-input edge cases with zero exceptions.
  - Model metrics unchanged (`CatBoost + isotonic` Test PR-AUC `0.8631`, ROC-AUC `0.9723`).

## Phase 7 — Engineering Quality Upgrade (2026-12-04)
- **What changed & why**:
  - Built FastAPI service `api/main.py` (`/health`, `/predict`, `/predict_batch`, `/explain`) with Pydantic v2 validation.
  - Added `Dockerfile`, `docker-compose.yml`, and `.dockerignore` for containerised API + dashboard deployment (Docker build not executed locally as Docker is not installed on this host).
  - Added `src/tracking.py` logging every training run's params, metrics, data hash, and artifacts to `reports/experiment_runs.jsonl`.
  - Added `pyproject.toml` (`ruff` and `black`), `.github/workflows/ci.yml`, `scripts/run_all.bat`, `.gitignore`, and pinned tested package versions in `requirements.txt` and `requirements-dev.txt`.
  - Expanded tests to 23 tests across `tests/test_pipeline.py`, `tests/test_api.py`, and `tests/test_dashboard_and_xai.py`.
- **Verification**:
  - `ruff check src api dashboard tests run_pipeline.py`: `All checks passed!`.
  - `pytest -v tests`: `23 passed in 19.71s`.
  - Live `uvicorn api.main:app` HTTP `/health` check returned `200 OK` (`{"status":"ok","model":"CatBoost","calibration":"isotonic","threshold":0.18}`).

## Phase 8 — Documentation and Report Assets (2026-12-04)
- **What changed & why**:
  - Created and executed `notebooks/01_walkthrough.ipynb` inside the project `venv` kernel (`261 KB` with saved outputs and plots).
  - Created `scripts/generate_docs.py` to generate `README.md` (with Mermaid architecture diagram) and `REPORT.md` programmatically from `models/` and `reports/`.
  - Created `PRESENTATION_OUTLINE.md` (10 slides with figure mapping and speaker notes), `VIVA_QA.md` (25 examiner Q&As), `RUN_GUIDE.md` (Windows `cmd` instructions), and `scripts/check_numbers.py`.
- **Verification**:
  - `nbconvert --execute` succeeded (`exit code 0`), `scripts/check_numbers.py` passed all metric-consistency and path-leak checks.

## Phase 9 — Fresh Verification & Final Packaging (2026-12-04)
- **What changed & why**:
  - Deleted `models/`, `reports/`, and `venv/`, created a brand-new `venv`, installed pinned dependencies from `requirements.txt` and `requirements-dev.txt`, and rebuilt everything from scratch (`python run_pipeline.py`).
  - Added `build_model_card()` to `scripts/generate_docs.py` and verified zero metric drift or path leaks via `scripts/check_numbers.py`.
  - Re-executed `notebooks/01_walkthrough.ipynb` cleanly in the fresh `venv` and packaged `purchase-intent-xai-v2.zip` (excluding `venv/`, caches, and `*.zip`).
- **Final Verified Metrics (`CatBoost` + `isotonic` calibration)**:
  - 5x3 Repeated Stratified CV: PR-AUC `0.8500 +/- 0.0155`, ROC-AUC `0.9686`.
  - Held-out Test (`n=2,400`): ROC-AUC `0.9728` (`[0.9669, 0.9785]`), PR-AUC `0.8650` (`[0.8321, 0.8978]`), Brier `0.0471`, LogLoss `0.1533`.
  - At OOF profit threshold `0.16`: Recall `0.9363`, Precision `0.6128`, F1 `0.7408`, Accuracy `0.8971`.
  - Early-session model (`without_PageValues`, threshold `0.20`): ROC-AUC `0.8496`, PR-AUC `0.5596`, Brier `0.0951`.
  - All `23/23` pytest tests and `ruff check` passed.

## Phase 10 — Requirements Gap Closure (2026-12-04)
- **Why**: a line-by-line check against the 9 project instructions and the PRD (`Purchase_Intent_XAI_PRD`) found a few PRD items not yet met. See `REQUIREMENTS_CHECKLIST.md`.
- **What changed**:
  - **Decision Tree** added to the model comparison (PRD §4.5 names six algorithms: LR, DT, RF, XGBoost, LightGBM, CatBoost). 12 candidates now; Decision Tree CV PR-AUC `0.8060`, significantly below CatBoost (corrected t-test p < 0.001). Selected model unchanged (`CatBoost`, isotonic, threshold `0.16`).
  - **`POST /predict`** now returns `prediction`, `probability`, `confidence`, and the **top 5 contributing features** with direction (PRD §4.7). Added FastAPI lifespan (model + SHAP explainer loaded once at startup) and structured request logging middleware. New test: unseen categories are handled (`handle_unknown="ignore"`).
  - **MLflow tracking** (`src/tracking.py: log_mlflow_run`): one parent run per training with a nested run per candidate model, metrics, params, model signature, and registration of `PurchaseIntentModel` in the model registry (rollback path). Local `sqlite:///mlflow.db` by default, overridable via `MLFLOW_TRACKING_URI`.
  - **Interactive Plotly EDA chart** (`src/eda.py: build_interactive_eda`, saved to `reports/figures/eda_interactive_month_visitor.html`) and an expanded EDA section in `notebooks/01_walkthrough.ipynb` with a one-line takeaway under every figure.
  - **CI**: added `black --check` and a Docker build + `/health` smoke-test job. Code base formatted with black.
  - **Docker**: non-root user, `HEALTHCHECK`, `.env` support in `docker-compose.yml`; added `.env.example` and `docs/aws_deployment.md` (ECR + ECS Fargate / EC2, MLflow on AWS, rollback, cost control).
  - Corrected out-of-date figures in `VIVA_QA.md` and `PRESENTATION_OUTLINE.md` (e.g. profit threshold `0.18` -> `0.16`, calibration Brier/ECE, LIME/SHAP agreement) to match the current artifacts.
- **Verification**: `run_pipeline.py` reproduces identical CatBoost metrics (test ROC-AUC `0.9728`, PR-AUC `0.8650`, recall `0.9363` @ `0.16`); 24/24 pytest pass; ruff + black clean; notebook executes with 0 errors; all 8 dashboard pages render with 0 exceptions; `check_numbers.py` passes.

## Phase 11 — Dashboard Redesign and Submission Clean-up (2026-12-04)
- **Dashboard** (`dashboard/`): new shared theme module `ui.py` (colour-blind-safe palette, Plotly template, friendly feature names, page headers), logo, grouped icon navigation (`st.navigation`: Analytics / Prediction / Model / Business), bordered KPI cards, sidebar footer with model, threshold, training date and API status.
  - *Overview*: hero banner, 6 KPI cards, model-ranking dot plot, full vs early-session comparison, "how it works" strip.
  - *Customer behaviour*: conversion funnel, month x visitor-type heatmap (cells < 30 sessions hidden), browsing-depth and exit-rate charts.
  - *Live prediction*: scenario presets (typical, window shopper, cart abandoner, ready buyer), two-panel layout, gauge with threshold, verdict, early-model score, SHAP driver chart, counterfactuals.
  - *Potential buyers*: probability bars, priority, suggested action, lift KPI, CSV export. *Performance & ROI*: profit headline vs nudging everyone, evaluation figures in tabs. *Explainability*: interactive SHAP + permutation charts, one explained case per outcome, trust metrics. *Insights & actions*: six computed insight cards.
- **Organisation**: supporting documents moved to `docs/` (`RUN_GUIDE.md`, `VIVA_QA.md`, `PRESENTATION_OUTLINE.md`, `AUDIT.md`, project brief); screenshots retaken for every page; caches, CatBoost logs and the old zip removed; `scripts/make_submission_zip.py` builds a clean submission archive.
- **Tests**: added a dashboard page smoke test (25 tests).
