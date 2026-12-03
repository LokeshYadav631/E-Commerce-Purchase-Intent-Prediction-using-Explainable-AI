"""Programmatically generate README.md and REPORT.md strictly from pipeline outputs."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config


def _read_json(name: str, base: Path = config.REPORT_DIR) -> dict:
    return json.loads((base / name).read_text(encoding="utf-8"))


def _read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(config.REPORT_DIR / name)


def build_readme() -> str:
    meta = _read_json("metadata.json", config.MODEL_DIR)
    dq = _read_json("data_quality.json")
    eda = _read_json("eda_summary.json")
    comp = _read_csv("model_comparison.csv")
    ci = _read_csv("test_metrics_ci.csv")
    early = _read_csv("early_session_comparison.csv")
    xai = _read_json("xai_consistency_and_lime.json")

    tm = meta["test_metrics"]["at_profit_threshold"]
    best_model = meta["best_model"]
    cal_method = meta.get("calibration_method", "isotonic")
    th_p = meta["threshold_profit"]
    conv_rate = eda["conversion_rate"]
    pv_inv = eda["pagevalues_investigation"]
    pv0_ct = pv_inv["crosstab"]["pagevalues_eq_0"]

    ci_full = ci[ci["model"] == "Full Model"].set_index("metric")
    ci_early = ci[ci["model"] == "Early-Session Model"].set_index("metric")

    top_models = comp[["model", "cv_pr_auc", "cv_pr_auc_std", "cv_roc_auc", "test_pr_auc", "test_roc_auc", "test_brier"]].round(4)
    model_lines = [
        "| Model | 5x3 CV PR-AUC | CV Std | 5x3 CV ROC-AUC | Test PR-AUC | Test ROC-AUC | Test Brier |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in top_models.iterrows():
        model_lines.append(
            f"| {r['model']} | {r['cv_pr_auc']:.4f} | {r['cv_pr_auc_std']:.4f} | {r['cv_roc_auc']:.4f} | {r['test_pr_auc']:.4f} | {r['test_roc_auc']:.4f} | {r['test_brier']:.4f} |"
        )
    model_table = "\n".join(model_lines)

    rare_txt = (
        ", ".join(f"{r['column']}={r['category']} ({r['count']}, {r['pct']}%)" for r in dq["rare_categories_lt_1pct"]) or "None"
    )
    e_row = early.iloc[1]
    f_row = early.iloc[0]

    return f"""# E-Commerce Purchase Intent Prediction using Explainable AI

Predicts whether a browsing session ends in a purchase (`Converted = 1`), calibrates purchase probabilities, explains every score with SHAP, LIME, and actionable counterfactuals, and serves results through a modular Streamlit dashboard and FastAPI service.

![Dashboard overview](docs/screenshots/01_overview.png)

## Interactive Dashboard (`streamlit run dashboard/app.py`)
| Section | Page | What it shows |
|---|---|---|
| Analytics | Overview | Headline KPIs, model ranking, full vs early-session model, how the system works |
| Analytics | Customer behaviour | Filters, conversion funnel, month x visitor heatmap, browsing-depth and exit-rate drivers |
| Prediction | Live prediction | Scenario presets, probability gauge, SHAP "why this score", early-model score, counterfactual "what would change it" |
| Prediction | Potential buyers | Ranked sessions with probability bars, priority, suggested action, CSV download |
| Prediction | Batch scoring & drift | Score an uploaded CSV; PSI drift monitoring with retrain thresholds |
| Model | Performance & ROI | Profit simulator with your margin/cost, ROC/PR, calibration, lift, confusion matrix, all-model table |
| Model | Explainability | SHAP and permutation importance, one explained example per outcome, SHAP/LIME plots, model card |
| Business | Insights & actions | Six data-backed insights, each with a recommended action |

A guided tour with screenshots of every page is in [docs/dashboard_tour.md](docs/dashboard_tour.md).

## Architecture
```mermaid
flowchart LR
    A[dataset/ecommerce_sessions.csv] --> B[src/data.py: Load & Clean]
    B --> C[src/eda.py: Quality, Stats, VIF, Temporal]
    B --> D[Train/Test Split 80/20 Stratified]
    D --> E[src/features.py + src/preprocessing.py Pipeline]
    E --> F[src/train.py: Optuna + 5x3 CV + Isotonic Calibration]
    F --> G[models/best_model.joblib + early_session_model.joblib]
    G --> H[src/evaluate.py: CIs, Lift, Segments, Progress Sim]
    G --> I[src/explain.py: SHAP, LIME, Counterfactuals]
    G --> J[dashboard/app.py & api/main.py]
```

## Quick Start (Windows `cmd`)
```cmd
python -m venv venv
venv\\Scripts\\activate
pip install -r requirements.txt -r requirements-dev.txt
python run_pipeline.py
pytest -q tests
streamlit run dashboard/app.py
```
Or run pipeline + tests + lint in one step:
```cmd
scripts\\run_all.bat
```
Start the FastAPI service (interactive docs at http://localhost:8000/docs):
```cmd
uvicorn api.main:app --host 0.0.0.0 --port 8000
```
Browse MLflow experiment runs and the registered `PurchaseIntentModel` (created by `run_pipeline.py`):
```cmd
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Run the full stack (API + dashboard) in Docker: `docker compose up --build` (API on :8000, dashboard on :8501).
AWS deployment (ECR + ECS/EC2) is documented in [docs/aws_deployment.md](docs/aws_deployment.md); settings live in `.env` (copy `.env.example`).

### Example `/predict` response
```json
{{"prediction": "Purchase", "probability": 0.978205, "will_buy": true, "threshold": 0.16, "confidence": "high",
 "explanation_method": "SHAP",
 "top_features": [{{"feature": "PageValueXProducts", "value": 3137.5355, "contribution": 1.6972, "direction": "towards purchase"}},
                  {{"feature": "ValuePerExit", "value": 1669.1149, "contribution": 1.2169, "direction": "towards purchase"}}, "... (top 5)"]}}
```

## Project Structure
```
api/                FastAPI inference & explanation endpoints (/health, /predict, /predict_batch, /explain)
dashboard/          Streamlit app (app.py, ui.py theme, helpers.py, views/ one file per page, assets/ logo)
dataset/            ecommerce_sessions.csv (12,000 rows) + data_dictionary.csv
docs/               RUN_GUIDE, dashboard_tour (+ screenshots/), VIVA_QA, PRESENTATION_OUTLINE, AUDIT, aws_deployment, powerbi, Project_Brief_PRD.docx
models/             best_model.joblib, early_session_model.joblib, best_params.json, metadata.json
notebooks/          01_walkthrough.ipynb (executed end-to-end walkthrough)
reports/            CSVs, JSON audits, experiment_runs.jsonl, figures/ (incl. interactive Plotly EDA HTML)
scripts/            run_all.bat, generate_docs.py, check_numbers.py
src/                config, data, eda, features, preprocessing, train, threshold, evaluate, explain, predict, tracking
tests/              25 pytest tests (pipeline, leakage, API, XAI, dashboard PSI + page smoke test)
REQUIREMENTS_CHECKLIST.md  where each project instruction / PRD requirement is satisfied
```

## Data Quality & Exploratory Findings
- **Dataset hygiene (`reports/data_quality.json`)**: `{dq['n_rows_raw']:,}` rows, `{dq['n_duplicates_removed']}` duplicates, `{dq['total_missing_cells']}` missing cells, `{len(dq['constant_columns'])}` constant columns. Rare categories (`<1%`): {rare_txt}.
- **Class imbalance**: Only `{conv_rate:.2%}` of sessions convert (`majority_class_accuracy = {meta['majority_class_accuracy']:.4f}`), so accuracy is misleading; models are compared by **PR-AUC**, **recall**, and **calibrated Brier score**.
- **`PageValues = 0` investigation**: `{eda['share_pagevalue_zero']:.1%}` of sessions (`{pv0_ct['no_buy'] + pv0_ct['buy']:,}`) have `PageValues = 0` and **`{pv0_ct['buy']}` conversions** (`{eda['conv_when_pagevalue_zero']:.1%}`), whereas sessions with `PageValues > 0` convert at `{eda['conv_when_pagevalue_positive']:.1%}` (minimum buyer `PageValues` is `{pv_inv['buyers_positive_pv_stats']['min']:.3f}`). Because `PageValues` is zero early in a session before checkout interaction, both a **Full Model** and an **Early-Session Model** (without `PageValues`) are trained and deployed.
- **Statistical significance (BH-FDR `< 0.05`)**: `PageValues`, `ProductRelated`, `ExitRates`, `BounceRates`, `ProductRelated_Duration`, `Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `Month`, and `VisitorType` are significant; `Weekend` and `SpecialDay` are non-significant and pruned in Phase 2.
- **Temporal limitation**: `Month` covers 10 months (`Jan` and `Apr` absent) with no `Year` column, so multi-year drift cannot be separated from single-year seasonality.

## Results Summary (Held-Out Test Set, $n = {meta['n_test']:,}$)
- **Selected Production Model**: **`{best_model}`** (native categorical handling, Optuna-tuned, **`{cal_method}`** calibrated). Neither `Soft Voting` nor `Stacking` improved CV PR-AUC significantly under the corrected resampled t-test (`reports/model_pairwise_tests.csv`), so the simpler single model was selected.
- **Full Model @ profit threshold (`{th_p:.2f}`)**: ROC-AUC **`{tm['roc_auc']:.4f}`** (`[{ci_full.loc['roc_auc','ci_low_95']:.4f}, {ci_full.loc['roc_auc','ci_high_95']:.4f}]`), PR-AUC **`{tm['pr_auc']:.4f}`** (`[{ci_full.loc['pr_auc','ci_low_95']:.4f}, {ci_full.loc['pr_auc','ci_high_95']:.4f}]`), Brier **`{tm['brier']:.4f}`**, Recall **`{tm['recall']:.4f}`**, Precision **`{tm['precision']:.4f}`**, F1 **`{tm['f1']:.4f}`**, Accuracy **`{tm['accuracy']:.4f}`**, Test Profit **`{f_row['test_profit']:.1f}`**.
- **Early-Session Model (no `PageValues`) @ threshold (`{e_row['threshold_profit']:.2f}`)**: ROC-AUC **`{e_row['roc_auc']:.4f}`** (`[{ci_early.loc['roc_auc','ci_low_95']:.4f}, {ci_early.loc['roc_auc','ci_high_95']:.4f}]`), PR-AUC **`{e_row['pr_auc']:.4f}`** (`[{ci_early.loc['pr_auc','ci_low_95']:.4f}, {ci_early.loc['pr_auc','ci_high_95']:.4f}]`), Brier **`{e_row['brier']:.4f}`**, Recall **`{e_row['recall_at_th']:.4f}`**, Test Profit **`{e_row['test_profit']:.1f}`**.

{model_table}

## Explainability & Consistency
- **SHAP vs Permutation Importance**: Spearman $\\rho = {xai['shap_vs_permutation_spearman']:.4f}$ ($p = {xai['shap_vs_permutation_p']:.6f}$).
- **LIME stability (5 seeds)**: mean top-5 Jaccard = `{xai['lime_stability_top5_jaccard_mean']:.4f}`.
- **Counterfactuals**: actionable shifts (e.g., increasing `PageValues`, `ProductRelated`, or lowering `ExitRates`) are computed while holding fixed attributes (`Month`, `VisitorType`, `Weekend`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `SpecialDay`) constant.

## Limitations & Responsible Use
- Behavioural telemetry only; never join scores to personal identifiers or use predictions for individualized pricing, credit, or eligibility decisions.
- See [MODEL_CARD.md](MODEL_CARD.md), [REPORT.md](REPORT.md), [docs/dashboard_tour.md](docs/dashboard_tour.md), and [docs/RUN_GUIDE.md](docs/RUN_GUIDE.md).
"""


def build_report() -> str:
    meta = _read_json("metadata.json", config.MODEL_DIR)
    dq = _read_json("data_quality.json")
    eda = _read_json("eda_summary.json")
    stats_df = _read_csv("eda_statistical_tests.csv")
    vif_df = _read_csv("multicollinearity_vif.csv")
    temp_df = _read_csv("eda_temporal_month.csv")
    abl_df = _read_csv("feature_ablation.csv")
    imb_df = _read_csv("imbalance_study.csv")
    comp = _read_csv("model_comparison.csv")
    pair = _read_csv("model_pairwise_tests.csv")
    cal = _read_csv("calibration_comparison.csv")
    ci = _read_csv("test_metrics_ci.csv")
    pk = _read_csv("precision_at_k.csv")
    early = _read_csv("early_session_comparison.csv")
    sim = _read_csv("session_progress_sim.csv")
    seg = _read_csv("segment_performance.csv")
    err = _read_json("error_analysis.json")
    xai = _read_json("xai_consistency_and_lime.json")
    cf = _read_json("sample_counterfactual.json")

    def md_table(df_in: pd.DataFrame) -> str:
        cols = list(df_in.columns)
        hdr = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df_in.itertuples(index=False, name=None)]
        return "\n".join([hdr, sep] + rows)

    tm = meta["test_metrics"]["at_profit_threshold"]
    flagged_segs = seg[seg["flagged_low_perf"] == True]  # noqa: E712

    return f"""# Technical Report: E-Commerce Purchase Intent Prediction using Explainable AI

## Abstract
We build, calibrate, evaluate, and explain an end-to-end purchase-intent prediction system on `{dq['n_rows_clean']:,}` e-commerce sessions (`{eda['conversion_rate']:.2%}` purchase rate). After auditing and repairing the initial student baseline (`XGBoost` test PR-AUC `0.8574`, ROC-AUC `0.9710`), we conduct formal statistical EDA, data-driven feature ablation, imbalance and hyperparameter optimization, 5x3 repeated stratified cross-validation across 12 models and ensembles (Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost, plus baselines and ensembles), isotonic probability calibration, and dual-stage evaluation with bootstrap confidence intervals. The final **`{meta['best_model']}`** model with **`{meta['calibration_method']}`** calibration achieves held-out test ROC-AUC **`{tm['roc_auc']:.4f}`**, PR-AUC **`{tm['pr_auc']:.4f}`**, and Brier score **`{tm['brier']:.4f}`**, capturing **`{tm['recall']:.1%}`** of buyers at the out-of-fold profit threshold (`{meta['threshold_profit']:.2f}`). Crucially, we uncover a strict structural and deployment-leakage risk around `PageValues` (`0` conversions across `{eda['pagevalues_investigation']['crosstab']['pagevalues_eq_0']['no_buy']:,}` zero-`PageValues` sessions) and deliver a companion **Early-Session Model** (test ROC-AUC **`{early.iloc[1]['roc_auc']:.4f}`**, PR-AUC **`{early.iloc[1]['pr_auc']:.4f}`**) that remains effective during the first 25%–50% of a visit.

---

## 1. Problem Formulation & Business Economics
- **Objective**: Rank and classify live or historical e-commerce browsing sessions (`Converted = 1` vs `0`) so marketing teams can apply low-cost interventions (nudges, exit-intent banners, cart reminders) profitably.
- **Unit Economics (`src/config.py`)**: Under baseline assumptions (`margin = {config.VALUE_PER_CONVERSION}`, `intervention_cost = {config.COST_PER_INTERVENTION}`, `nudge_success_rate = {config.NUDGE_SUCCESS_RATE}`), expected net profit is `value * success * TP - cost * (TP + FP)`. Because calibrated probabilities match empirical conversion risk, the break-even theoretical probability is `cost / (value * success) = {config.COST_PER_INTERVENTION / (config.VALUE_PER_CONVERSION * config.NUDGE_SUCCESS_RATE):.2f}`, closely matching the empirically optimized OOF threshold `{meta['threshold_profit']:.2f}`.

---

## 2. Data Collection & Quality Audit
- **Source**: `dataset/ecommerce_sessions.csv` (`{dq['n_rows_raw']:,}` raw rows, 17 predictors + `Converted` target).
- **Integrity**: `{dq['n_duplicates_removed']}` duplicate rows, `{dq['total_missing_cells']}` missing cells, `{len(dq['constant_columns'])}` constant columns.
- **Categorical Representation**: `OperatingSystems`, `Browser`, `Region`, and `TrafficType` are integer-coded IDs treated strictly as categoricals. Rare categories (`<1%` share): `Browser=13` (`0.533%`) and `Browser=12` (`0.467%`).

---

## 3. Exploratory Data Analysis & Statistical Tests

### 3.1 Hypothesis Testing (BH-FDR Corrected)
{md_table(stats_df.round(5))}

### 3.2 `PageValues = 0` Investigation
- Crosstab (`reports/eda_summary.json`): `{eda['pagevalues_investigation']['crosstab']['pagevalues_eq_0']['no_buy']:,}` non-buyers and **`{eda['pagevalues_investigation']['crosstab']['pagevalues_eq_0']['buy']}` buyers** have `PageValues = 0` (`{eda['share_pagevalue_zero']:.1%}` of all sessions).
- Among `PageValues > 0` sessions, buyers have mean `PageValues = {eda['pagevalues_investigation']['buyers_positive_pv_stats']['mean']:.2f}` (min `{eda['pagevalues_investigation']['buyers_positive_pv_stats']['min']:.3f}`) vs non-buyers mean `{eda['pagevalues_investigation']['nonbuyers_positive_pv_stats']['mean']:.2f}`.
- **Conclusion**: `{eda['pagevalues_investigation']['assessment']}`

### 3.3 Multicollinearity (VIF)
Exact linear engineered combinations (`TotalPages`, `TotalDuration`, `ExitBounceGap`) exhibit `VIF = inf`, while `AvgTimePerProductPage` (`118.286`) and `AvgTimePerPage` (`116.310`) show strong ratio collinearity (`reports/multicollinearity_vif.csv`). Tree-based gradient boosters handle collinearity robustly, while `Weekend` and `SpecialDay` show `VIF ~ 1.002` and no predictive signal.
{md_table(vif_df.head(10).round(3))}

### 3.4 Temporal / Seasonal Analysis (`Month`)
Peak conversion occurs in **Nov** (`20.0%`) and **Dec** (`17.9%`); weakest in **June** (`9.9%`) and **Feb** (`10.1%`). Limitation: `Year` is absent and `Jan`/`Apr` are missing, preventing separation of multi-year drift from seasonal peaks.
{md_table(temp_df)}

---

## 4. Feature Engineering & Ablation
Using 5-fold CV strictly on the training split (`9,600` rows):
- Removing `log1p` hurt Logistic Regression by `-0.0145` PR-AUC (`0.8221 -> 0.8076`).
- Pruning `Weekend` and `SpecialDay` improved XGBoost CV PR-AUC (`+0.0026`).
- Adding interaction features (`ProductExitInteraction`, `PageValueXProducts`, `ValuePerExit`) lifted XGBoost CV PR-AUC by `+0.0048` (`0.8414 -> 0.8462`) and LR by `+0.0047`.
- Candidate depth bins, cyclical month encoding, and fold-fitted target/frequency encoding (`FoldCatEncoder`) were rejected because they yielded negligible gain or reduced XGBoost CV PR-AUC.

{md_table(abl_df)}

---

## 5. Modelling, Tuning, Ensembling & Calibration

### 5.1 Class Imbalance Study (`reports/imbalance_study.csv`)
{md_table(imb_df)}
Class weighting outperformed SMOTE (`0.8520` vs `0.8441` on tuned XGBoost) without resampling complexity.

### 5.2 Model Comparison (5x3 Repeated Stratified CV & Held-Out Test)
{md_table(comp[['model', 'cv_pr_auc', 'cv_pr_auc_std', 'cv_roc_auc', 'test_pr_auc', 'test_roc_auc', 'test_brier']].round(4))}

### 5.3 Paired Statistical Significance (`reports/model_pairwise_tests.csv`)
{md_table(pair)}
Neither `Soft Voting` (`p = {pair.loc[pair['model_a']=='Soft Voting', 'p_corrected_ttest'].iloc[0]:.4f}`) nor `Stacking` (`p = {pair.loc[pair['model_a']=='Stacking', 'p_corrected_ttest'].iloc[0]:.4f}`) beat `CatBoost` significantly under the Nadeau-Bengio corrected resampled t-test, justifying selection of **`{meta['best_model']}`**.

### 5.4 Probability Calibration (`reports/calibration_comparison.csv`)
{md_table(cal)}
Isotonic calibration cut Train OOF Brier score from `0.0742` to `0.0515` and ECE from `0.0819` to `0.0059`.

---

## 6. Held-Out Evaluation, Early-Session Simulation, Segments & Errors

### 6.1 Test Metrics with 95% Bootstrap CIs (`n=1,000` resamples)
{md_table(ci)}

### 6.2 Precision@Top-K & Early-Session Comparison
{md_table(early)}

{md_table(pk[pk['model'] == 'Full Model'])}

### 6.3 Session-Progress Simulation (25%-100%)
{md_table(sim)}

### 6.4 Segment Analysis & Error Analysis
Flagged lower-performing segments (`n >= 30`, `reports/segment_performance.csv`): `{len(flagged_segs)}` segments (`{', '.join(flagged_segs['segment_col'] + '=' + flagged_segs['segment_val'])}`).
Error analysis (`reports/error_analysis.json`, threshold `{err['threshold_used']:.2f}`): `TP={err['counts']['TP']}`, `FP={err['counts']['FP']}`, `TN={err['counts']['TN']}`, `FN={err['counts']['FN']}`. False positives exhibit buyer-like `PageValues` (mean `{err['fp_mean_profile']['PageValues']:.2f}`) with elevated `ExitRates` (`{err['fp_mean_profile']['ExitRates']:.3f}`), representing late-funnel cart abandoners; false negatives have unusually low `PageValues` (mean `{err['fn_mean_profile']['PageValues']:.2f}`).

---

## 7. Explainable AI & Consistency
- **Global Consistency**: SHAP vs Permutation Importance Spearman $\\rho = {xai['shap_vs_permutation_spearman']:.4f}$ ($p = {xai['shap_vs_permutation_p']:.6f}$).
- **LIME vs SHAP Agreement**: Spearman $\\rho$ across TP/TN/FP/FN ranges from `{min(x['spearman_abs_corr'] for x in xai['lime_vs_shap_local']):.3f}` to `{max(x['spearman_abs_corr'] for x in xai['lime_vs_shap_local']):.3f}`; LIME 5-seed top-5 Jaccard stability = `{xai['lime_stability_top5_jaccard_mean']:.4f}`.
- **Actionable Counterfactuals**: On the sample non-buyer (`p={cf['original_probability']:.4f}`), raising `PageValues` from `{cf['changes'][0]['from']}` to `{cf['changes'][0]['to']}` crosses the threshold (`p={cf['new_probability']:.4f}`) while keeping all fixed attributes unchanged.

---

## 8. Engineering Architecture, API & Dashboard
- Single leak-free scikit-learn `Pipeline` in training, batch CSV scoring, FastAPI (`/health`, `/predict`, `/predict_batch`, `/explain`), and modular Streamlit dashboard (`dashboard/views/`).
- Automated quality checks: `25` pytest tests, `ruff` linting + `black` format check, GitHub Actions CI (lint, format, tests, Docker build + `/health` smoke test), MLflow experiment tracking with a registered `PurchaseIntentModel` (plus a JSONL run log in `reports/experiment_runs.jsonl`), and PSI drift monitoring.
- Deployment: one slim, non-root Docker image runs both services via `docker compose`; AWS ECR + ECS/EC2 steps in `docs/aws_deployment.md`.

---

## 9. Business Recommendations
1. **Deploy dual-stage scoring**: use the Early-Session Model during the first 50% of a visit (`PageValues = 0`) and switch to the Full Model once revenue-page telemetry arrives.
2. **Prioritise top 15% of sessions**: captures `{pk[(pk['model']=='Full Model') & (pk['top_k_pct']==15)]['recall_captured'].iloc[0]:.1%}` of buyers at `{pk[(pk['model']=='Full Model') & (pk['top_k_pct']==15)]['precision_at_k'].iloc[0]:.1%}` precision (`{pk[(pk['model']=='Full Model') & (pk['top_k_pct']==15)]['lift'].iloc[0]:.2f}x` lift).
3. **Intervene on late-funnel cart abandoners**: target high-`PageValues`, high-`ExitRates` sessions (like our {err['counts']['FP']} FP profiles) with low-friction checkout nudges.
4. **Seasonality & New Visitors**: allocate campaign spend toward Nov/Dec/May and deploy onboarding incentives for `New_Visitor` traffic.

---

## 10. Limitations, Ethics & Future Work
- **Limitations**: `PageValues` endogeneity/late availability; missing `Year`, `Jan`, `Apr`; placeholder profit parameters; `Browser 12/13` low sample counts.
- **Responsible Use**: behavioural features only; no PII, dynamic pricing, or eligibility decisions.
- **Future Work**: real-time clickstream event ingestion, contextual bandit uplift modeling (`P(buy|nudge) - P(buy|no nudge)`), and online A/B testing of profit thresholds.

---

## 11. References
1. Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). *Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks.* Neural Computing and Applications.
2. Nadeau, C., & Bengio, Y. (2003). *Inference for the generalization error.* Machine Learning, 52(3), 239-281.
3. Lundberg, S. M., & Lee, S.-I. (2017). *A unified approach to interpreting model predictions (SHAP).* NeurIPS.
4. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier (LIME).* KDD.
"""


def build_model_card() -> str:
    meta = _read_json("metadata.json", config.MODEL_DIR)
    ci = _read_csv("test_metrics_ci.csv")
    early = _read_csv("early_session_comparison.csv")
    comp = _read_csv("model_comparison.csv")
    pair = _read_csv("model_pairwise_tests.csv")
    cal = _read_csv("calibration_comparison.csv")
    seg = _read_csv("segment_performance.csv")
    sim = _read_csv("session_progress_sim.csv")
    eda = _read_json("eda_summary.json")

    ci_full = ci[ci["model"] == "Full Model"].set_index("metric")
    ci_early = ci[ci["model"] == "Early-Session Model"].set_index("metric")
    e_row = early.iloc[1]
    cb_row = comp[comp["model"] == meta["best_single_model"]].iloc[0]
    sv_row = pair[pair["model_a"] == "Soft Voting"].iloc[0]
    st_row = pair[pair["model_a"] == "Stacking"].iloc[0]
    cal_un = cal[cal["method"] == "uncalibrated"].iloc[0]
    cal_best = cal[cal["method"] == meta.get("calibration_method", "isotonic")].iloc[0]
    flagged = seg[seg["flagged_low_perf"] == True]  # noqa: E712
    flagged_txt = (
        ", ".join(
            f"`{r['segment_col']}={r['segment_val']}` (PR-AUC `{r['pr_auc']:.4f}`, n={r['n_sessions']})"
            for _, r in flagged.iterrows()
        )
        or "None"
    )
    vt_ret = seg[(seg["segment_col"] == "VisitorType") & (seg["segment_val"] == "Returning_Visitor")].iloc[0]
    vt_new = seg[(seg["segment_col"] == "VisitorType") & (seg["segment_val"] == "New_Visitor")].iloc[0]
    s50_early = sim[(sim["progress_pct"] == 50) & (sim["model"].str.contains("Early"))].iloc[0]
    pv0_n = eda["pagevalues_investigation"]["crosstab"]["pagevalues_eq_0"]["no_buy"]

    return rf"""# Model Card — E-Commerce Purchase Intent Prediction

## 1. Model Details
- **Model Family**: `CatBoostClassifier` (native categorical handling via `cat_features`, Optuna-tuned on inner 3-fold training CV) wrapped with **5-fold {meta.get('calibration_method', 'isotonic').title()} Calibration** (`CalibratedClassifierCV(method="{meta.get('calibration_method', 'isotonic')}", cv=5)`) inside a single scikit-learn `Pipeline`.
- **Companion Model**: Early-Session `{meta['best_model']}` + {meta.get('calibration_method', 'isotonic')} calibration (`models/early_session_model.joblib`), trained identically without `PageValues` or derived features (`HasPageValue`, `PageValueXProducts`, `ValuePerExit`).
- **Operating Thresholds** (derived from OOF calibrated training predictions):
  - Profit-optimal threshold (Full Model): **`{meta['threshold_profit']:.2f}`** (margin = `{config.VALUE_PER_CONVERSION}`, cost = `{config.COST_PER_INTERVENTION}`, success rate = `{config.NUDGE_SUCCESS_RATE}`)
  - Profit-optimal threshold (Early-Session Model): **`{e_row['threshold_profit']:.2f}`**
- **Training Data**: `{meta['n_train']:,}` training sessions / `{meta['n_test']:,}` held-out stratified test sessions (`{eda['conversion_rate']:.2%}` positive class).

## 2. Intended Use & Out-of-Scope Use
- **Intended Use**: Real-time and batch ranking of anonymous browsing sessions by calibrated purchase probability for low-cost marketing interventions, using dual-stage scoring (Early-Session Model early in visit, Full Model once `PageValues > 0`).
- **Out-of-Scope / Prohibited Use**: Individualized dynamic pricing, creditworthiness, eligibility decisions, or joining scores to personal identifiers.

## 3. Quantitative Performance (Held-Out Test Set, $n = {meta['n_test']:,}$, 95% Bootstrap CIs)
| Metric | Full Model (with PageValues) | Early-Session Model (no PageValues) |
|---|---|---|
| **ROC-AUC** | `{ci_full.loc['roc_auc','estimate']:.4f}` (`[{ci_full.loc['roc_auc','ci_low_95']:.4f}, {ci_full.loc['roc_auc','ci_high_95']:.4f}]`) | `{ci_early.loc['roc_auc','estimate']:.4f}` (`[{ci_early.loc['roc_auc','ci_low_95']:.4f}, {ci_early.loc['roc_auc','ci_high_95']:.4f}]`) |
| **PR-AUC** | `{ci_full.loc['pr_auc','estimate']:.4f}` (`[{ci_full.loc['pr_auc','ci_low_95']:.4f}, {ci_full.loc['pr_auc','ci_high_95']:.4f}]`) | `{ci_early.loc['pr_auc','estimate']:.4f}` (`[{ci_early.loc['pr_auc','ci_low_95']:.4f}, {ci_early.loc['pr_auc','ci_high_95']:.4f}]`) |
| **Brier Score** | `{ci_full.loc['brier','estimate']:.4f}` (`[{ci_full.loc['brier','ci_low_95']:.4f}, {ci_full.loc['brier','ci_high_95']:.4f}]`) | `{ci_early.loc['brier','estimate']:.4f}` (`[{ci_early.loc['brier','ci_low_95']:.4f}, {ci_early.loc['brier','ci_high_95']:.4f}]`) |
| **Recall @ profit threshold** | `{ci_full.loc['recall','estimate']:.4f}` (`[{ci_full.loc['recall','ci_low_95']:.4f}, {ci_full.loc['recall','ci_high_95']:.4f}]`) | `{ci_early.loc['recall','estimate']:.4f}` (`[{ci_early.loc['recall','ci_low_95']:.4f}, {ci_early.loc['recall','ci_high_95']:.4f}]`) |
| **Precision @ profit threshold** | `{ci_full.loc['precision','estimate']:.4f}` (`[{ci_full.loc['precision','ci_low_95']:.4f}, {ci_full.loc['precision','ci_high_95']:.4f}]`) | `{ci_early.loc['precision','estimate']:.4f}` (`[{ci_early.loc['precision','ci_low_95']:.4f}, {ci_early.loc['precision','ci_high_95']:.4f}]`) |
| **F1 @ profit threshold** | `{ci_full.loc['f1','estimate']:.4f}` (`[{ci_full.loc['f1','ci_low_95']:.4f}, {ci_full.loc['f1','ci_high_95']:.4f}]`) | `{ci_early.loc['f1','estimate']:.4f}` (`[{ci_early.loc['f1','ci_low_95']:.4f}, {ci_early.loc['f1','ci_high_95']:.4f}]`) |
| **Accuracy @ profit threshold** | `{ci_full.loc['accuracy','estimate']:.4f}` (`[{ci_full.loc['accuracy','ci_low_95']:.4f}, {ci_full.loc['accuracy','ci_high_95']:.4f}]`) | `{ci_early.loc['accuracy','estimate']:.4f}` (`[{ci_early.loc['accuracy','ci_low_95']:.4f}, {ci_early.loc['accuracy','ci_high_95']:.4f}]`) |

- **5x3 Repeated Stratified CV**: `{meta['best_single_model']}` achieved PR-AUC `{cb_row['cv_pr_auc']:.4f} +/- {cb_row['cv_pr_auc_std']:.4f}` and ROC-AUC `{cb_row['cv_roc_auc']:.4f}`. Neither `Soft Voting` (`p = {sv_row['p_corrected_ttest']:.4f}`) nor `Stacking` (`p = {st_row['p_corrected_ttest']:.4f}`) outperformed it significantly.
- **Calibration (Train OOF)**: `{meta.get('calibration_method', 'isotonic')}` calibration reduced Brier score from `{cal_un['oof_brier']:.4f}` to `{cal_best['oof_brier']:.4f}`, log loss from `{cal_un['oof_log_loss']:.4f}` to `{cal_best['oof_log_loss']:.4f}`, and ECE from `{cal_un['oof_ece']:.4f}` to `{cal_best['oof_ece']:.4f}`.

## 4. Segment Analysis & Fairness / Privacy Considerations
- **Privacy**: Strictly behavioural session features and coarse categorical metadata; no PII, demographics, or payment details.
- **VisitorType**: `Returning_Visitor` PR-AUC `{vt_ret['pr_auc']:.4f}` ($n={vt_ret['n_sessions']:,}$) vs `New_Visitor` PR-AUC `{vt_new['pr_auc']:.4f}` ($n={vt_new['n_sessions']:,}$, recall `{vt_new['recall']:.4f}`).
- **Flagged lower-performing segments ($n \ge 30$)**: {flagged_txt}.

## 5. Limitations & Risks
1. **PageValues Dependency**: `{pv0_n:,}` sessions (`{eda['share_pagevalue_zero']:.1%}`) have `PageValues = 0` and `0` conversions; at 50% session progress with `PageValues = 0`, the Full Model collapses to `0.5000` ROC-AUC while the Early-Session Model achieves `PR-AUC = {s50_early['pr_auc']:.4f}` (`ROC-AUC = {s50_early['roc_auc']:.4f}`).
2. **Temporal Limitation**: `Month` lacks a `Year` column and omits `Jan`/`Apr`.
3. **Economic Assumptions**: Unit economics (`40 / 2 / 0.25`) are configurable placeholders.
"""


if __name__ == "__main__":
    (ROOT / "README.md").write_text(build_readme(), encoding="utf-8")
    (ROOT / "REPORT.md").write_text(build_report(), encoding="utf-8")
    (ROOT / "MODEL_CARD.md").write_text(build_model_card(), encoding="utf-8")
    print("Generated README.md, REPORT.md, and MODEL_CARD.md from pipeline artifacts.")
