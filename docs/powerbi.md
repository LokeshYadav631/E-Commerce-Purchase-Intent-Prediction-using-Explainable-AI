# Connecting Pipeline Outputs to Power BI (`docs/powerbi.md`)

All pipeline outputs are exported as standard UTF-8 CSV files inside `reports/` so a Power BI Desktop report can consume them directly without Python scripting inside Power BI.

## 1. Recommended Power BI Tables
Import these files via **Home -> Get Data -> Text/CSV**:
1. **`reports/test_sessions_scored.csv`** (Fact table — 2,400 held-out sessions with all raw attributes, `Converted` ground truth, `proba` calibrated full-model score, and `early_proba` early-session score).
2. **`reports/model_comparison.csv`** (Model benchmark summary across 5x3 repeated CV and held-out test).
3. **`reports/segment_performance.csv`** (Precomputed PR-AUC, ROC-AUC, precision, recall, F1, Brier, and low-performance flags by `Month`, `VisitorType`, `Region`, and `TrafficType`).
4. **`reports/precision_at_k.csv`** (Top-K targeting precision, recall captured, and lift).
5. **`reports/eda_temporal_month.csv`** (Monthly volume, conversion rates, and 95% Wilson CIs).

## 2. Suggested Power BI Measures (DAX)
```dax
Conversion Rate = AVERAGE('test_sessions_scored'[Converted])
Avg Calibrated Prob = AVERAGE('test_sessions_scored'[proba])
Flagged Sessions = CALCULATE(COUNTROWS('test_sessions_scored'), 'test_sessions_scored'[proba] >= 0.18)
Expected Net Profit =
VAR TP = CALCULATE(COUNTROWS('test_sessions_scored'), 'test_sessions_scored'[proba] >= 0.18, 'test_sessions_scored'[Converted] = 1)
VAR Targeted = [Flagged Sessions]
RETURN (40 * 0.25 * TP) - (2 * Targeted)
```

## 3. Refreshing Data
Whenever `python run_pipeline.py` finishes, click **Refresh** in Power BI Desktop to pull updated scores and segment metrics.
