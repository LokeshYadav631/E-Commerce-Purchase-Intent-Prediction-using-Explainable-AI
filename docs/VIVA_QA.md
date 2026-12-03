# Viva / Examiner Q&A (`VIVA_QA.md`)

1. **Why is PR-AUC used for model selection instead of accuracy?**  
   Only `15.72%` of sessions convert (`1,886 / 12,000`). A majority-class dummy classifier achieves `84.28%` accuracy with zero buyer recall. PR-AUC focuses directly on precision and recall for the rare positive (purchase) class.

2. **How do you prevent data leakage in preprocessing and feature engineering?**  
   All feature engineering, median/mode imputation, `log1p`, scaling, one-hot encoding, calibration, and threshold selection live inside a single `sklearn.pipeline.Pipeline` (or inner CV loops) fitted strictly on the `9,600`-row training split (`test_no_leakage_scaler_and_imputer_fit_on_train_only` verifies this). The `2,400`-row test set is held out until final reporting.

3. **Why are `OperatingSystems`, `Browser`, `Region`, and `TrafficType` not scaled as numbers?**  
   They are integer-coded nominal IDs (`Region 3` is not numerically "greater than" `Region 1`). Linear and one-hot models encode them with `OneHotEncoder(handle_unknown="ignore")`, while `CatBoostNative` handles them natively via `cat_features`.

4. **Why did you prune `Weekend` and `SpecialDay`?**  
   In Phase 1 hypothesis testing (BH-FDR corrected), `Weekend` ($p_{adj}=0.882$) and `SpecialDay` ($p_{adj}=0.681$) showed no statistically significant relationship with conversion. Pruning them in Phase 2 changed CV PR-AUC only within noise (XGBoost `0.8444 -> 0.8438`, Logistic Regression `0.8221 -> 0.8227`), so they were removed as non-contributing features (simpler model, same performance).

5. **Which newly engineered features helped, and which were rejected?**  
   Adding interaction features (`ProductExitInteraction`, `PageValueXProducts`, `ValuePerExit`) improved CV PR-AUC on Logistic Regression (`+0.0047`) and slightly on XGBoost (`+0.0003`). Binned product depth, cyclical `Month` (`sin`/`cos`), and fold-fitted target+frequency encoding (`TrafficType`, `Region`) were rejected because they offered negligible gain or hurt XGBoost CV.

6. **Why did `log1p` scaling matter even though tree models are scale-invariant?**  
   Tree models are invariant to monotonic feature scaling (`0.8444` with or without `log1p` on XGBoost), but removing `log1p` dropped Logistic Regression CV PR-AUC from `0.8221` to `0.8076` (`-0.0145`) due to heavy right skew in page counts and durations.

7. **Why did you choose class weights over SMOTE?**  
   In our `imblearn.pipeline.Pipeline` study (`reports/imbalance_study.csv`), SMOTE inside CV folds lowered CV PR-AUC on both Logistic Regression (`0.8268 -> 0.8239`) and XGBoost (`0.8514 -> 0.8447`), whereas class weighting improved XGBoost (`0.8501 -> 0.8514`) with zero synthetic-data distortion.

8. **How did you avoid optimistic bias during hyperparameter tuning?**  
   Optuna tuned `XGBoost`, `LightGBM`, and `CatBoost` using an inner 3-fold stratified CV strictly inside the `9,600`-row training split, while model comparison used 5x3 repeated stratified CV and final reporting used the untouched `2,400`-row test set.

9. **Why use the Nadeau-Bengio corrected resampled t-test instead of a standard paired t-test across CV folds?**  
   Folds in 5x3 repeated CV overlap and are not independent samples, so a naive paired t-test underestimates variance and inflates false positives. The Nadeau-Bengio correction adjusts variance by `1/n + n_test/n_train`.

10. **Why did you select `CatBoost` instead of `Stacking` or `Soft Voting`?**  
    Although `Stacking` (`0.8512`) and `Soft Voting` (`0.8511`) edged out `CatBoost` (`0.8500`) slightly in mean CV PR-AUC, the corrected resampled t-test showed neither improvement was statistically significant ($p = 0.2296$ and $p = 0.4161$). Following Occam's razor, we kept the simpler single model.

11. **Why is probability calibration necessary after using `class_weight="balanced"`?**  
    Balancing class weights shifts predicted probabilities upward toward `0.5`, harming probability trustworthiness (`OOF Brier = 0.0758`, `ECE = 0.0848`). Five-fold isotonic calibration aligns predicted probabilities with true conversion rates (`Brier = 0.0513`, `ECE = 0.0039`).

12. **Why is the profit-optimal threshold `0.16` so close to `0.20`?**  
    Under calibrated probabilities, the theoretical break-even threshold is `cost / (margin * success_rate) = 2 / (40 * 0.25) = 0.20`. Out-of-fold profit optimization finds `0.16`, demonstrating direct alignment between calibration and economic decision theory.

13. **What is the `PageValues = 0` issue, and is it leakage?**  
    `55.1%` of sessions (`6,612 / 12,000`) have `PageValues = 0` and `0` conversions, while the minimum `PageValues` among all `1,886` buyers is `3.003`. Because `PageValues` reflects revenue-page exposure near checkout, it acts as deployment-time leakage when scoring visitors early in a session.

14. **How does the Early-Session Model solve the `PageValues` risk?**  
    We train a companion `CatBoost` + isotonic pipeline (`models/early_session_model.joblib`) with `PageValues`, `HasPageValue`, `PageValueXProducts`, and `ValuePerExit` removed (`test_early_session_model_ignores_pagevalues` verifies invariance). In our 25%–50% session-progress simulation, it achieves `0.83–0.84` ROC-AUC while the Full Model collapses to `0.50`.

15. **What does the lift and precision@top-k analysis show?**  
    Ranking test sessions by calibrated probability captures `57.3%` of all buyers in the top 10% (`90.0%` precision, `5.73x` lift) and `77.2%` of buyers in the top 15% (`80.8%` precision, `5.15x` lift).

16. **How do false positives and false negatives differ in your error analysis?**  
    False positives (`223` sessions) look like late-funnel cart abandoners: high mean `PageValues` (`33.33`) combined with high `ExitRates` (`0.042`). False negatives (`24` sessions) converted despite unusually low `PageValues` (`9.62`).

17. **What are the limits of the `Month` seasonality finding?**  
    `November` (`20.0%`) and `December` (`17.9%`) convert highest, while `June` (`9.9%`) and `February` (`10.1%`) convert lowest, but the dataset lacks a `Year` column and omits `Jan` and `Apr`, so multi-year trends cannot be separated from single-year campaigns.

18. **Why do SHAP top features and Permutation Importance differ slightly?**  
    `shap_global_importance.csv` runs on the transformed feature matrix (splitting importance across `HasPageValue`, `PageValues`, `PageValueXProducts`, `ValuePerExit`), whereas `permutation_importance.csv` shuffles the 17 raw input columns. Their rankings still correlate strongly (Spearman $\rho = 0.911$, $p = 0.000002$).

19. **How consistent and stable is LIME compared to SHAP?**  
    LIME agrees closely with SHAP on clear TP (`rho = 0.685`) and FP (`rho = 0.736`) cases, but diverges more on TN (`rho = 0.419`) and FN (`rho = 0.444`) because linear local surrogates struggle on curved tree boundaries. Across 5 random seeds, LIME's top-5 feature Jaccard stability is `0.750`.

20. **How do counterfactuals ensure recommendations are realistic?**  
    `counterfactual_local()` searches minimal realistic shifts only over actionable levers (`PageValues`, `ProductRelated`, `ProductRelated_Duration`, `ExitRates`, `BounceRates`, `Administrative`), explicitly holding fixed attributes (`Month`, `VisitorType`, `Region`, `Browser`, `OperatingSystems`, `TrafficType`, `Weekend`, `SpecialDay`) constant.

21. **How does the dashboard detect production data drift?**  
    The **Batch scoring & monitoring** tab computes the Population Stability Index (PSI) between `reports/background_sample.csv` and new uploaded data across core numeric features, raising warnings at `PSI >= 0.10` (moderate) and `PSI >= 0.25` (significant shift).

22. **Why did you use `CatBoostNative` instead of one-hot encoding for CatBoost?**  
    Passing raw string categories via `cat_features` lets CatBoost compute native categorical splits (`one_hot_max_size=25`) without exploding sparse dummy matrices, achieving the highest single-model 5x3 CV PR-AUC (`0.8500`).

23. **How is the API protected against invalid inputs or train/serve skew?**  
    `api/main.py` validates every request field with Pydantic v2 (`ge=0`, `le=1` bounds) and passes inputs directly into the exact serialized `Pipeline` (`models/best_model.joblib`), ensuring zero preprocessing skew.

24. **What ethical or fairness guardrails apply to this system?**  
    No personal identifiers are used, and segment performance (`VisitorType`, `Month`, `Region`, `TrafficType`) is audited (`segment_performance.csv`). Scores are strictly restricted to low-cost marketing nudges and prohibited for individualized pricing, credit, or eligibility.

25. **How can someone reproduce every metric and document from scratch?**  
    Delete `models/` and `reports/`, run `python run_pipeline.py`, run `python scripts/generate_docs.py`, run `python scripts/check_numbers.py`, and run `pytest -q tests`.
