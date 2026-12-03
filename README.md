# E-Commerce Purchase Intent Prediction using Explainable AI

Predicts whether a browsing session ends in a purchase (`Converted = 1`), calibrates purchase probabilities, explains every score with SHAP, LIME, and actionable counterfactuals, and serves results through a modular Streamlit dashboard and FastAPI service.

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
venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
python run_pipeline.py
pytest -q tests
streamlit run dashboard/app.py
```
Or run pipeline + tests + lint in one step:
```cmd
scripts\run_all.bat
```
Start the FastAPI service:
```cmd
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

## Project Structure
```
api/                FastAPI inference & explanation endpoints (/health, /predict, /predict_batch, /explain)
dashboard/          Modular Streamlit app (app.py, helpers.py, views/)
dataset/            ecommerce_sessions.csv (12,000 rows) + data_dictionary.csv
docs/               dashboard_tour.md (+ screenshots/) and powerbi.md
models/             best_model.joblib, early_session_model.joblib, best_params.json, metadata.json
notebooks/          01_walkthrough.ipynb (executed end-to-end walkthrough)
reports/            CSVs, JSON audits, experiment_runs.jsonl, figures/
scripts/            run_all.bat, generate_docs.py, check_numbers.py
src/                config, data, eda, features, preprocessing, train, threshold, evaluate, explain, predict, tracking
tests/              23 pytest tests (pipeline, leakage, API, XAI, dashboard PSI)
```

## Data Quality & Exploratory Findings
- **Dataset hygiene (`reports/data_quality.json`)**: `12,000` rows, `0` duplicates, `0` missing cells, `0` constant columns. Rare categories (`<1%`): Browser=13 (64, 0.533%), Browser=12 (56, 0.467%).
- **Class imbalance**: Only `15.72%` of sessions convert (`majority_class_accuracy = 0.8429`), so accuracy is misleading; models are compared by **PR-AUC**, **recall**, and **calibrated Brier score**.
- **`PageValues = 0` investigation**: `55.1%` of sessions (`6,612`) have `PageValues = 0` and **`0` conversions** (`0.0%`), whereas sessions with `PageValues > 0` convert at `35.0%` (minimum buyer `PageValues` is `3.003`). Because `PageValues` is zero early in a session before checkout interaction, both a **Full Model** and an **Early-Session Model** (without `PageValues`) are trained and deployed.
- **Statistical significance (BH-FDR `< 0.05`)**: `PageValues`, `ProductRelated`, `ExitRates`, `BounceRates`, `ProductRelated_Duration`, `Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `Month`, and `VisitorType` are significant; `Weekend` and `SpecialDay` are non-significant and pruned in Phase 2.
- **Temporal limitation**: `Month` covers 10 months (`Jan` and `Apr` absent) with no `Year` column, so multi-year drift cannot be separated from single-year seasonality.

## Results Summary (Held-Out Test Set, $n = 2,400$)
- **Selected Production Model**: **`CatBoost`** (native categorical handling, Optuna-tuned, **`isotonic`** calibrated). Neither `Soft Voting` nor `Stacking` improved CV PR-AUC significantly under the corrected resampled t-test (`reports/model_pairwise_tests.csv`), so the simpler single model was selected.
- **Full Model @ profit threshold (`0.16`)**: ROC-AUC **`0.9728`** (`[0.9669, 0.9785]`), PR-AUC **`0.8650`** (`[0.8321, 0.8978]`), Brier **`0.0471`**, Recall **`0.9363`**, Precision **`0.6128`**, F1 **`0.7408`**, Accuracy **`0.8971`**, Test Profit **`2378.0`**.
- **Early-Session Model (no `PageValues`) @ threshold (`0.22`)**: ROC-AUC **`0.8496`** (`[0.8286, 0.8703]`), PR-AUC **`0.5596`** (`[0.5078, 0.6165]`), Brier **`0.0951`**, Recall **`0.6684`**, Test Profit **`1480.0`**.

| Model | 5x3 CV PR-AUC | CV Std | 5x3 CV ROC-AUC | Test PR-AUC | Test ROC-AUC | Test Brier |
|---|---|---|---|---|---|---|
| Stacking | 0.8514 | 0.0155 | 0.9686 | 0.8651 | 0.9726 | 0.0495 |
| Soft Voting | 0.8511 | 0.0155 | 0.9686 | 0.8638 | 0.9724 | 0.0706 |
| CatBoost | 0.8500 | 0.0155 | 0.9686 | 0.8643 | 0.9727 | 0.0729 |
| XGBoost | 0.8497 | 0.0158 | 0.9683 | 0.8604 | 0.9721 | 0.0696 |
| LightGBM | 0.8490 | 0.0157 | 0.9680 | 0.8590 | 0.9717 | 0.0701 |
| Random Forest | 0.8447 | 0.0146 | 0.9679 | 0.8425 | 0.9709 | 0.0518 |
| HistGradientBoosting | 0.8379 | 0.0162 | 0.9652 | 0.8434 | 0.9691 | 0.0634 |
| MLP Baseline | 0.8360 | 0.0189 | 0.9641 | 0.8537 | 0.9703 | 0.0491 |
| Logistic Regression | 0.8256 | 0.0184 | 0.9649 | 0.8234 | 0.9688 | 0.0767 |
| Single-Feature (PageValues) | 0.7706 | 0.0243 | 0.9579 | 0.7609 | 0.9591 | 0.0781 |
| Majority Dummy | 0.1572 | 0.0002 | 0.5000 | 0.1571 | 0.5000 | 0.1571 |

## Explainability & Consistency
- **SHAP vs Permutation Importance**: Spearman $\rho = 0.9107$ ($p = 0.000002$).
- **LIME stability (5 seeds)**: mean top-5 Jaccard = `0.7500`.
- **Counterfactuals**: actionable shifts (e.g., increasing `PageValues`, `ProductRelated`, or lowering `ExitRates`) are computed while holding fixed attributes (`Month`, `VisitorType`, `Weekend`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `SpecialDay`) constant.

## Limitations & Responsible Use
- Behavioural telemetry only; never join scores to personal identifiers or use predictions for individualized pricing, credit, or eligibility decisions.
- See [MODEL_CARD.md](MODEL_CARD.md), [REPORT.md](REPORT.md), [docs/dashboard_tour.md](docs/dashboard_tour.md), and [RUN_GUIDE.md](RUN_GUIDE.md).
