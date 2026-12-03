# Model Card — E-Commerce Purchase Intent Prediction

## 1. Model Details
- **Model Family**: `CatBoostClassifier` (native categorical handling via `cat_features`, Optuna-tuned on inner 3-fold training CV) wrapped with **5-fold Isotonic Calibration** (`CalibratedClassifierCV(method="isotonic", cv=5)`) inside a single scikit-learn `Pipeline`.
- **Companion Model**: Early-Session `CatBoost` + isotonic calibration (`models/early_session_model.joblib`), trained identically without `PageValues` or derived features (`HasPageValue`, `PageValueXProducts`, `ValuePerExit`).
- **Operating Thresholds** (derived from OOF calibrated training predictions):
  - Profit-optimal threshold (Full Model): **`0.16`** (margin = `40.0`, cost = `2.0`, success rate = `0.25`)
  - Profit-optimal threshold (Early-Session Model): **`0.22`**
- **Training Data**: `9,600` training sessions / `2,400` held-out stratified test sessions (`15.72%` positive class).

## 2. Intended Use & Out-of-Scope Use
- **Intended Use**: Real-time and batch ranking of anonymous browsing sessions by calibrated purchase probability for low-cost marketing interventions, using dual-stage scoring (Early-Session Model early in visit, Full Model once `PageValues > 0`).
- **Out-of-Scope / Prohibited Use**: Individualized dynamic pricing, creditworthiness, eligibility decisions, or joining scores to personal identifiers.

## 3. Quantitative Performance (Held-Out Test Set, $n = 2,400$, 95% Bootstrap CIs)
| Metric | Full Model (with PageValues) | Early-Session Model (no PageValues) |
|---|---|---|
| **ROC-AUC** | `0.9728` (`[0.9669, 0.9785]`) | `0.8496` (`[0.8286, 0.8703]`) |
| **PR-AUC** | `0.8650` (`[0.8321, 0.8978]`) | `0.5596` (`[0.5078, 0.6165]`) |
| **Brier Score** | `0.0471` (`[0.0415, 0.0531]`) | `0.0951` (`[0.0873, 0.1033]`) |
| **Recall @ profit threshold** | `0.9363` (`[0.9108, 0.9599]`) | `0.6684` (`[0.6211, 0.7151]`) |
| **Precision @ profit threshold** | `0.6128` (`[0.5701, 0.6518]`) | `0.4846` (`[0.4364, 0.5293]`) |
| **F1 @ profit threshold** | `0.7408` (`[0.7063, 0.7712]`) | `0.5619` (`[0.5196, 0.6000]`) |
| **Accuracy @ profit threshold** | `0.8971` (`[0.8842, 0.9088]`) | `0.8362` (`[0.8208, 0.8521]`) |

- **5x3 Repeated Stratified CV**: `CatBoost` achieved PR-AUC `0.8500 +/- 0.0155` and ROC-AUC `0.9686`. Neither `Soft Voting` (`p = 0.5013`) nor `Stacking` (`p = 0.3145`) outperformed it significantly.
- **Calibration (Train OOF)**: `isotonic` calibration reduced Brier score from `0.0758` to `0.0513`, log loss from `0.2308` to `0.1636`, and ECE from `0.0848` to `0.0039`.

## 4. Segment Analysis & Fairness / Privacy Considerations
- **Privacy**: Strictly behavioural session features and coarse categorical metadata; no PII, demographics, or payment details.
- **VisitorType**: `Returning_Visitor` PR-AUC `0.8697` ($n=2,083$) vs `New_Visitor` PR-AUC `0.7803` ($n=287$, recall `0.9200`).
- **Flagged lower-performing segments ($n \ge 30$)**: `Month=Aug` (PR-AUC `0.7100`, n=95), `Month=Feb` (PR-AUC `0.7544`, n=68), `Region=9` (PR-AUC `0.6647`, n=69), `TrafficType=9` (PR-AUC `0.7036`, n=115), `TrafficType=12` (PR-AUC `0.7038`, n=120), `TrafficType=7` (PR-AUC `0.7718`, n=125), `TrafficType=6` (PR-AUC `0.7876`, n=114), `VisitorType=New_Visitor` (PR-AUC `0.7803`, n=287).

## 5. Limitations & Risks
1. **PageValues Dependency**: `6,612` sessions (`55.1%`) have `PageValues = 0` and `0` conversions; at 50% session progress with `PageValues = 0`, the Full Model collapses to `0.5000` ROC-AUC while the Early-Session Model achieves `PR-AUC = 0.5445` (`ROC-AUC = 0.8402`).
2. **Temporal Limitation**: `Month` lacks a `Year` column and omits `Jan`/`Apr`.
3. **Economic Assumptions**: Unit economics (`40 / 2 / 0.25`) are configurable placeholders.
