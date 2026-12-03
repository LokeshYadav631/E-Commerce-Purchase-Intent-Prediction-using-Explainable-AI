# Project Audit (`AUDIT.md`)

**Date:** 2026-12-03  
**Project:** E-Commerce Purchase Intent Prediction using Explainable AI (`<project-root>`)

## 1. Initial State & What Was Broken or Incomplete
1. **LIME execution never wired into pipeline (`src/explain.py`)**: `lime_local()` was defined but never invoked by `run_pipeline.py` or `tests/`, and `generate_global_explanations()` always used `occlusion_local()` for worked local examples even when `shap` was installed.
2. **SHAP sampling edge case (`src/explain.py`)**: `make_shap_fn()` called `shap.sample(background_t, 100)` unconditionally, which raises `ValueError` whenever a background sample has fewer than 100 rows.
3. **Training background sample size (`src/train.py`)**: `Xtr.sample(1500, ...)` assumed at least 1,500 training rows, breaking small-sample/smoke runs. Also output directories were not created inside `run_training()`.
4. **Feature engineering NaN handling (`src/features.py`)**:
   - `d["Weekend"].astype(int)` raised `IntCastingNaNError` if `Weekend` was `NaN` at inference time, preventing the downstream `SimpleImputer` from running.
   - `d[c].astype(str)` turned missing categorical values into literal `"nan"` strings instead of letting `SimpleImputer(strategy="most_frequent")` impute them, and float-encoded integer IDs (e.g. `1.0`) turned into `"1.0"` instead of `"1"`.
5. **Log transform safety (`src/preprocessing.py`)**: `FunctionTransformer(np.log1p, ...)` produced `NaN` and `RuntimeWarning` if negative numeric inputs ever reached `LOG_COLS`.
6. **Dashboard Arrow serialization error & widget bounds (`dashboard/app.py`)**:
   - On the **Explainability** page, `st.dataframe(pd.DataFrame(v["top_drivers"]).round(3))` threw `pyarrow.lib.ArrowInvalid: ("Could not convert 'Sep' with type str: tried to convert to double", ...)` whenever `top_drivers` contained mixed float and string values.
   - On **Live prediction**, `pool.sample(1)` had no empty-pool fallback if no test session exceeded `0.7` (or `< 0.05`), and fixed `max_value` on `number_input` widgets (`500`, `20000`, `5000`) could fail if a sampled/baseline session exceeded those bounds.
7. **Missing engineering/evaluation capabilities (for Phases 1–8)**:
   - Empty `notebooks/` directory (no walkthrough notebook).
   - No statistical hypothesis tests, data quality report, or multicollinearity check in EDA.
   - No feature ablation, hyperparameter tuning, LightGBM/CatBoost, probability calibration, bootstrap CIs, lift/gains, early-session model, segment analysis, counterfactuals, API, Docker, or CI.

## 2. What Was Fixed in Phase 0
- **`src/features.py`**: Added `_to_cat_str()` to preserve `NaN` for downstream imputation while formatting integer-coded IDs cleanly; coerced `Weekend` safely via `pd.to_numeric(..., errors="coerce")` and guarded `PageValues.fillna(0)`.
- **`src/preprocessing.py`**: Replaced raw `np.log1p` with top-level picklable `safe_log1p()` clipping negative values at `0.0`.
- **`src/train.py`**: Used `min(1500, len(Xtr))` for background sampling and ensured `MODEL_DIR`, `REPORT_DIR`, and `FIG_DIR` exist before saving artifacts.
- **`src/explain.py`**: Bounded `shap.sample(background_t, min(100, len(background_t)))`; updated `generate_global_explanations()` to use `shap_local()` when SHAP is available and generate `reports/sample_lime_explanation.json` + `reports/figures/xai_04_lime_sample.png` when LIME is available.
- **`dashboard/app.py`**: Fixed mixed-type `value` column serialization on **Explainability** by formatting as strings; added empty-pool fallback and dynamic `max_value` bounds on **Live prediction**.

## 3. Verified Phase 0 State
- `run_pipeline.py` runs end-to-end with exit code `0` (XGBoost selected: CV PR-AUC `0.8414`, CV ROC-AUC `0.9667`, test PR-AUC `0.8574`, test ROC-AUC `0.9710`).
- SHAP global plots (`xai_01_shap_beeswarm.png`, `xai_02_shap_bar.png`), SHAP local explanations (`sample_local_explanations.json`), and LIME sample explanation (`sample_lime_explanation.json`, `xai_04_lime_sample.png`) are all generated.
- All 4 existing `pytest` tests pass.
- All 7 Streamlit dashboard sections and Live prediction extreme inputs render without exceptions or Arrow errors.

## 4. What Remains (Phases 1–9)
- Phase 1: `reports/data_quality.json`, `PageValues=0` investigation, chi-square/Mann-Whitney statistical tests with effect sizes & FDR correction, multicollinearity/VIF, temporal/Month analysis.
- Phase 2: Feature ablation (`reports/feature_ablation.csv`), additional feature experiments, low-value feature pruning.
- Phase 3: LightGBM, CatBoost, baselines, imbalance comparison, Optuna tuning, repeated CV + paired stats, ensembling, probability calibration.
- Phase 4: Bootstrap CIs, lift/gains/precision@k, threshold sensitivity heatmap, early-session (no-PageValues) model, session-progress simulation, segment & error analysis.
- Phase 5: SHAP dependence + interaction plots, TP/TN/FP/FN waterfall plots, LIME vs SHAP agreement & stability, counterfactuals, `MODEL_CARD.md`.
- Phase 6: Modularize dashboard, batch CSV scoring, segment calibration, business simulator, PSI drift monitoring, Power BI docs + tour.
- Phase 7: FastAPI (`api/main.py`), Dockerfile + `docker-compose.yml`, experiment tracking, lint/format config, 20+ tests, GitHub Actions CI, Windows helper script, pinned requirements.
- Phase 8: `notebooks/01_walkthrough.ipynb`, updated `README.md`, `REPORT.md`, `PRESENTATION_OUTLINE.md`, `VIVA_QA.md`, `RUN_GUIDE.md`.
- Phase 9: Clean scratch rebuild verification, number consistency script, final `purchase-intent-xai-v2.zip`.
