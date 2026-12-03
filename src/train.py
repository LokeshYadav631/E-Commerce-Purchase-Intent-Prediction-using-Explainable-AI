"""Steps 5-6 - model development, tuning, repeated CV comparison, calibration, and saving."""

import hashlib
import json
import logging
import platform
from datetime import datetime, timezone
from typing import Dict, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from src import config
from src.features import add_features, run_feature_ablation
from src.preprocessing import build_pipeline, build_preprocessor
from src.threshold import best_threshold, profit_curve
from src.tracking import log_experiment_run, log_mlflow_run

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)


def _catboost_cols(drop: Tuple[str, ...] = config.LOW_VALUE_COLS) -> Tuple[list[str], list[str]]:
    cats = [c for c in config.CATEGORICAL_COLS if c not in drop]
    nums = [c for c in config.LOG_COLS + config.PLAIN_NUMERIC_COLS if c not in drop]
    return nums, cats


def _add_features_cat(df_in: pd.DataFrame, drop: Tuple[str, ...] = config.LOW_VALUE_COLS) -> pd.DataFrame:
    d = add_features(df_in)
    for c in config.CATEGORICAL_COLS:
        if c not in drop:
            d[c] = d[c].fillna("missing").astype(str)
    return d


class CatBoostNative(ClassifierMixin, BaseEstimator):
    """Sklearn-compatible CatBoost wrapper supporting native categorical features."""

    def __init__(
        self,
        iterations: int = 317,
        learning_rate: float = 0.042,
        depth: int = 3,
        l2_leaf_reg: float = 1.64,
        auto_class_weights: str = "Balanced",
        one_hot_max_size: int = 25,
        cat_features: Tuple[str, ...] = tuple(c for c in config.CATEGORICAL_COLS if c not in config.LOW_VALUE_COLS),
        random_seed: int = config.RANDOM_STATE,
    ):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.auto_class_weights = auto_class_weights
        self.one_hot_max_size = one_hot_max_size
        self.cat_features = cat_features
        self.random_seed = random_seed

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.feature_names_ = list(X.columns) if isinstance(X, pd.DataFrame) else None
        self.model_ = CatBoostClassifier(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            auto_class_weights=self.auto_class_weights,
            one_hot_max_size=self.one_hot_max_size,
            random_seed=self.random_seed,
            cat_features=list(self.cat_features),
            thread_count=-1,
            verbose=0,
            allow_writing_files=False,  # do not create catboost_info/ training logs
        )
        self.model_.fit(X, y)
        return self

    def _ensure_df(self, X):
        if isinstance(X, pd.DataFrame):
            return X
        if self.feature_names_ is not None:
            df_x = pd.DataFrame(X, columns=self.feature_names_)
            for c in self.cat_features:
                if c in df_x.columns:
                    df_x[c] = df_x[c].astype(str)
            return df_x
        return X

    def predict_proba(self, X):
        return self.model_.predict_proba(self._ensure_df(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_catboost_pipeline(clf: CatBoostNative, drop: Tuple[str, ...] = config.LOW_VALUE_COLS) -> Pipeline:
    """Build native-categorical pipeline for CatBoost."""
    nums, cats = _catboost_cols(drop)
    prep = ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), nums), ("cat", SimpleImputer(strategy="most_frequent"), cats)],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return Pipeline(
        [
            ("features", FunctionTransformer(_add_features_cat, kw_args={"drop": drop}, validate=False)),
            ("prep", prep),
            ("clf", clf),
        ]
    )


def _unwrap_clf(clf):
    if isinstance(clf, CalibratedClassifierCV):
        return clf.calibrated_classifiers_[0].estimator
    return clf


def metrics_at(y, proba, th: float = 0.5) -> dict:
    pred = (np.asarray(proba) >= th).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "brier": float(brier_score_loss(y, proba)),
        "log_loss": float(log_loss(y, np.clip(proba, 1e-7, 1 - 1e-7))),
    }


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mask.any():
            ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def tune_hyperparameters(Xtr: pd.DataFrame, ytr: pd.Series, spw: float, force: bool = False) -> dict:
    """Tune XGBoost, LightGBM, and CatBoost on inner 3-fold training CV only."""
    params_path = config.MODEL_DIR / "best_params.json"
    if params_path.exists() and not force:
        logger.info("Loaded existing tuned parameters from %s", params_path)
        return json.loads(params_path.read_text())

    cv_tune = StratifiedKFold(3, shuffle=True, random_state=config.RANDOM_STATE)

    def obj_xgb(trial):
        p = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 450),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "scale_pos_weight": spw,
            "eval_metric": "logloss",
            "n_jobs": -1,
            "random_state": config.RANDOM_STATE,
        }
        return float(
            cross_val_score(build_pipeline(XGBClassifier(**p)), Xtr, ytr, cv=cv_tune, scoring="average_precision").mean()
        )

    def obj_lgbm(trial):
        p = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 450),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 12, 48),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "class_weight": "balanced",
            "random_state": config.RANDOM_STATE,
            "verbose": -1,
            "n_jobs": -1,
        }
        return float(
            cross_val_score(build_pipeline(LGBMClassifier(**p)), Xtr, ytr, cv=cv_tune, scoring="average_precision").mean()
        )

    def obj_cb(trial):
        p = {
            "iterations": trial.suggest_int("iterations", 150, 350),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.12, log=True),
            "depth": trial.suggest_int("depth", 3, 5),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            "auto_class_weights": "Balanced",
            "one_hot_max_size": 25,
            "random_seed": config.RANDOM_STATE,
        }
        return float(
            cross_val_score(
                build_catboost_pipeline(CatBoostNative(**p)), Xtr, ytr, cv=cv_tune, scoring="average_precision"
            ).mean()
        )

    best_params = {}
    for name, fn, n_trials in [("XGBoost", obj_xgb, 12), ("LightGBM", obj_lgbm, 12), ("CatBoost", obj_cb, 8)]:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE))
        study.optimize(fn, n_trials=n_trials)
        best_params[name] = study.best_params
        logger.info("Optuna %s inner-CV PR-AUC: %.4f", name, study.best_value)

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    params_path.write_text(json.dumps(best_params, indent=2))
    return best_params


def run_imbalance_study(Xtr: pd.DataFrame, ytr: pd.Series, spw: float, best_params: dict) -> pd.DataFrame:
    """Compare no weighting vs class weights vs SMOTE (inside imblearn Pipeline) on training CV."""
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    xgb_p = {k: v for k, v in best_params["XGBoost"].items()}
    specs = [
        ("Logistic Regression", "None", build_pipeline(LogisticRegression(max_iter=3000, C=0.5))),
        (
            "Logistic Regression",
            "Class Weights",
            build_pipeline(LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced")),
        ),
        (
            "Logistic Regression",
            "SMOTE",
            ImbPipeline(
                [
                    ("features", FunctionTransformer(add_features, validate=False)),
                    ("prep", build_preprocessor()),
                    ("smote", SMOTE(random_state=config.RANDOM_STATE)),
                    ("clf", LogisticRegression(max_iter=3000, C=0.5)),
                ]
            ),
        ),
        (
            "XGBoost",
            "None",
            build_pipeline(XGBClassifier(**xgb_p, eval_metric="logloss", n_jobs=-1, random_state=config.RANDOM_STATE)),
        ),
        (
            "XGBoost",
            "Class Weights",
            build_pipeline(
                XGBClassifier(**xgb_p, scale_pos_weight=spw, eval_metric="logloss", n_jobs=-1, random_state=config.RANDOM_STATE)
            ),
        ),
        (
            "XGBoost",
            "SMOTE",
            ImbPipeline(
                [
                    ("features", FunctionTransformer(add_features, validate=False)),
                    ("prep", build_preprocessor()),
                    ("smote", SMOTE(random_state=config.RANDOM_STATE)),
                    ("clf", XGBClassifier(**xgb_p, eval_metric="logloss", n_jobs=-1, random_state=config.RANDOM_STATE)),
                ]
            ),
        ),
    ]
    rows = []
    for model_name, strat, pipe in specs:
        res = cross_validate(pipe, Xtr, ytr, cv=cv, scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1"})
        rows.append(
            {
                "model": model_name,
                "strategy": strat,
                "cv_pr_auc": float(res["test_pr_auc"].mean()),
                "cv_pr_auc_std": float(res["test_pr_auc"].std()),
                "cv_roc_auc": float(res["test_roc_auc"].mean()),
                "cv_f1": float(res["test_f1"].mean()),
            }
        )
    imb_df = pd.DataFrame(rows).round(4)
    imb_df.to_csv(config.REPORT_DIR / "imbalance_study.csv", index=False)
    return imb_df


def build_candidate_pipelines(
    spw: float, best_params: dict, drop: Tuple[str, ...] = config.LOW_VALUE_COLS
) -> Dict[str, Pipeline]:
    """Return all baseline, single, and ensemble pipelines."""
    seed = config.RANDOM_STATE
    xgb_p = dict(best_params["XGBoost"])
    lgbm_p = dict(best_params["LightGBM"])
    cb_p = dict(best_params["CatBoost"])
    cat_cols = tuple(c for c in config.CATEGORICAL_COLS if c not in drop)

    pv_prep = ColumnTransformer([("pv", "passthrough", ["PageValues"])], sparse_threshold=0)
    xgb_pipe = build_pipeline(
        XGBClassifier(**xgb_p, scale_pos_weight=spw, eval_metric="logloss", n_jobs=-1, random_state=seed), drop=drop
    )
    lgbm_pipe = build_pipeline(
        LGBMClassifier(**lgbm_p, class_weight="balanced", random_state=seed, verbose=-1, n_jobs=-1), drop=drop
    )
    cb_pipe = build_catboost_pipeline(
        CatBoostNative(**cb_p, auto_class_weights="Balanced", one_hot_max_size=25, cat_features=cat_cols, random_seed=seed),
        drop=drop,
    )

    models = {
        "Majority Dummy": build_pipeline(DummyClassifier(strategy="most_frequent"), drop=drop),
        "Single-Feature (PageValues)": Pipeline([("prep", pv_prep), ("clf", LogisticRegression(class_weight="balanced"))]),
        "Logistic Regression": build_pipeline(LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5), drop=drop),
        "Decision Tree": build_pipeline(
            DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=seed), drop=drop
        ),
        "MLP Baseline": build_pipeline(
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=seed), drop=drop
        ),
        "Random Forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=3,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed,
            ),
            drop=drop,
        ),
        "HistGradientBoosting": build_pipeline(
            HistGradientBoostingClassifier(
                learning_rate=0.06,
                max_iter=250,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                class_weight="balanced",
                random_state=seed,
            ),
            drop=drop,
        ),
        "LightGBM": lgbm_pipe,
        "XGBoost": xgb_pipe,
        "CatBoost": cb_pipe,
        "Soft Voting": VotingClassifier(
            [("xgb", clone(xgb_pipe)), ("lgbm", clone(lgbm_pipe)), ("cb", clone(cb_pipe))], voting="soft"
        ),
        "Stacking": StackingClassifier(
            [("xgb", clone(xgb_pipe)), ("lgbm", clone(lgbm_pipe)), ("cb", clone(cb_pipe))],
            final_estimator=LogisticRegression(max_iter=1000, C=1.0),
            cv=3,
            n_jobs=3,
        ),
    }
    if "PageValues" in drop:
        models.pop("Single-Feature (PageValues)", None)
    return models


def _corrected_resampled_ttest(a: np.ndarray, b: np.ndarray, n_splits: int = 5) -> Tuple[float, float, float]:
    """Nadeau & Bengio (2003) corrected resampled t-test + Wilcoxon for repeated k-fold CV."""
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    ratio = 1.0 / (n_splits - 1.0)
    var = float(np.var(d, ddof=1))
    denom = float(np.sqrt((1.0 / n + ratio) * var))
    t_stat = float(np.mean(d) / denom) if denom > 0 else 0.0
    p_corr = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    _, p_wilc = stats.wilcoxon(d) if np.any(d != 0) else (0.0, 1.0)
    return t_stat, p_corr, float(p_wilc)


def _calibrate_pipeline(base_pipe: Pipeline, method: str, cv: int = 5) -> Pipeline:
    """Place CalibratedClassifierCV inside the pipeline if base_pipe has features+prep+clf."""
    if "features" in base_pipe.named_steps and "prep" in base_pipe.named_steps:
        return Pipeline(
            [
                ("features", clone(base_pipe.named_steps["features"])),
                ("prep", clone(base_pipe.named_steps["prep"])),
                ("clf", CalibratedClassifierCV(clone(base_pipe.named_steps["clf"]), method=method, cv=cv)),
            ]
        )
    return CalibratedClassifierCV(clone(base_pipe), method=method, cv=cv)


def _file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _library_versions() -> dict:
    import joblib as jl
    import sklearn
    import xgboost
    import lightgbm
    import catboost

    vers = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "lightgbm": lightgbm.__version__,
        "catboost": catboost.__version__,
        "optuna": optuna.__version__,
        "joblib": jl.__version__,
    }
    try:
        import shap

        vers["shap"] = shap.__version__
    except ImportError:
        pass
    try:
        import lime

        vers["lime"] = getattr(lime, "__version__", "0.2.0.1")
    except ImportError:
        pass
    return vers


def run_training(df: pd.DataFrame) -> dict:
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)

    t = config.TARGET
    X, y = df.drop(columns=[t]), df[t]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    logger.info("Train %d / Test %d | positive rate %.3f | scale_pos_weight %.2f", len(Xtr), len(Xte), ytr.mean(), spw)

    full_run = len(Xtr) >= 1000
    if full_run:
        run_feature_ablation(Xtr, ytr)
        best_params = tune_hyperparameters(Xtr, ytr, spw, force=False)
        run_imbalance_study(Xtr, ytr, spw, best_params)
        rcvk = RepeatedStratifiedKFold(n_splits=config.CV_FOLDS, n_repeats=3, random_state=config.RANDOM_STATE)
    else:
        best_params = {
            "XGBoost": {"n_estimators": 80, "learning_rate": 0.05, "max_depth": 3},
            "LightGBM": {"n_estimators": 80, "learning_rate": 0.05, "num_leaves": 15},
            "CatBoost": {"iterations": 80, "learning_rate": 0.05, "depth": 3},
        }
        rcvk = StratifiedKFold(3, shuffle=True, random_state=config.RANDOM_STATE)

    cv5 = StratifiedKFold(config.CV_FOLDS if full_run else 3, shuffle=True, random_state=config.RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    candidates = build_candidate_pipelines(spw, best_params)
    if not full_run:
        candidates = {k: candidates[k] for k in ("Majority Dummy", "Logistic Regression", "XGBoost")}

    rows, fitted, test_proba, cv_pr_folds = [], {}, {}, {}
    for name, pipe in candidates.items():
        cvres = cross_validate(pipe, Xtr, ytr, cv=rcvk, scoring=scoring, n_jobs=1)
        pipe.fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        fitted[name], test_proba[name] = pipe, proba
        cv_pr_folds[name] = cvres["test_pr_auc"]
        row = {"model": name}
        for k in scoring:
            row[f"cv_{k}"] = float(np.mean(cvres[f"test_{k}"]))
            row[f"cv_{k}_std"] = float(np.std(cvres[f"test_{k}"]))
        for k, v in metrics_at(yte, proba, 0.5).items():
            row[f"test_{k}"] = float(v)
        rows.append(row)
        logger.info(
            "%-26s CV PR-AUC %.4f +/- %.4f | CV ROC-AUC %.4f | test PR-AUC %.4f",
            name,
            row["cv_pr_auc"],
            row["cv_pr_auc_std"],
            row["cv_roc_auc"],
            row["test_pr_auc"],
        )

    comp = pd.DataFrame(rows).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)
    comp.to_csv(config.REPORT_DIR / "model_comparison.csv", index=False)

    # Select best single model vs ensembles via paired corrected resampled t-test
    ensembles = {"Soft Voting", "Stacking"}
    single_rows = comp[~comp["model"].isin(ensembles)].reset_index(drop=True)
    best_single = str(single_rows.loc[0, "model"])

    pair_rows = []
    n_splits_val = config.CV_FOLDS if full_run else 3
    best_name = best_single
    for other in comp["model"]:
        if other == best_single:
            continue
        t_st, p_corr, p_wilc = _corrected_resampled_ttest(cv_pr_folds[other], cv_pr_folds[best_single], n_splits=n_splits_val)
        diff = float(np.mean(cv_pr_folds[other] - cv_pr_folds[best_single]))
        pair_rows.append(
            {
                "model_a": other,
                "model_b": best_single,
                "pr_auc_diff": round(diff, 5),
                "corrected_t": round(t_st, 4),
                "p_corrected_ttest": round(p_corr, 4),
                "p_wilcoxon": round(p_wilc, 4),
                "significant_05": bool(p_corr < 0.05),
            }
        )
        if other in ensembles and diff > 0 and p_corr < 0.05:
            best_name = other

    pd.DataFrame(pair_rows).to_csv(config.REPORT_DIR / "model_pairwise_tests.csv", index=False)
    logger.info("Selected winning model by evidence (simplicity + paired test): %s", best_name)

    base_winner = candidates[best_name]
    # Probability calibration evaluation on training OOF (no test leakage)
    oof_uncal = cross_val_predict(clone(base_winner), Xtr, ytr, cv=cv5, method="predict_proba")[:, 1]
    oof_sig = cross_val_predict(_calibrate_pipeline(base_winner, "sigmoid", cv=3), Xtr, ytr, cv=cv5, method="predict_proba")[:, 1]
    oof_iso = cross_val_predict(_calibrate_pipeline(base_winner, "isotonic", cv=3), Xtr, ytr, cv=cv5, method="predict_proba")[
        :, 1
    ]

    cal_rows = []
    oof_map = {"uncalibrated": oof_uncal, "sigmoid": oof_sig, "isotonic": oof_iso}
    for cal_name, p_oof in oof_map.items():
        cal_rows.append(
            {
                "method": cal_name,
                "oof_pr_auc": float(average_precision_score(ytr, p_oof)),
                "oof_roc_auc": float(roc_auc_score(ytr, p_oof)),
                "oof_brier": float(brier_score_loss(ytr, p_oof)),
                "oof_log_loss": float(log_loss(ytr, np.clip(p_oof, 1e-7, 1 - 1e-7))),
                "oof_ece": expected_calibration_error(ytr, p_oof),
            }
        )
    cal_df = pd.DataFrame(cal_rows).round(5)
    cal_df.to_csv(config.REPORT_DIR / "calibration_comparison.csv", index=False)

    # Pick best calibrated option (lowest Brier score among sigmoid/isotonic)
    cal_only = cal_df[cal_df["method"] != "uncalibrated"].sort_values("oof_brier").reset_index(drop=True)
    best_cal_method = str(cal_only.loc[0, "method"])
    logger.info(
        "Selected calibration method: %s (OOF Brier=%.4f, LogLoss=%.4f)",
        best_cal_method,
        float(cal_only.loc[0, "oof_brier"]),
        float(cal_only.loc[0, "oof_log_loss"]),
    )

    best = _calibrate_pipeline(base_winner, best_cal_method, cv=config.CV_FOLDS if full_run else 3)
    best.fit(Xtr, ytr)
    bp = best.predict_proba(Xte)[:, 1]
    test_proba[f"{best_name} ({best_cal_method})"] = bp

    # Value-based threshold from calibrated OOF predictions on TRAIN only (no test leakage)
    oof = cross_val_predict(_calibrate_pipeline(base_winner, best_cal_method, cv=3), Xtr, ytr, cv=cv5, method="predict_proba")[
        :, 1
    ]
    th_profit = best_threshold(ytr, oof)
    p, r, ths = precision_recall_curve(ytr, oof)
    f1s = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    th_f1 = float(ths[int(np.argmax(f1s))])

    final = {
        "at_0.5": metrics_at(yte, bp, 0.5),
        "at_f1_threshold": metrics_at(yte, bp, th_f1),
        "at_profit_threshold": metrics_at(yte, bp, th_profit),
    }
    cm = confusion_matrix(yte, (bp >= th_profit).astype(int)).tolist()
    base_acc = float(1 - yte.mean())

    # Early-session / no-PageValues model (same winning family + calibration, zero PageValues leakage)
    early_drop = config.LOW_VALUE_COLS + config.PAGEVALUE_DERIVED_COLS
    early_base = build_candidate_pipelines(spw, best_params, drop=early_drop)[best_name]
    early_pipe = _calibrate_pipeline(early_base, best_cal_method, cv=config.CV_FOLDS if full_run else 3)
    early_pipe.fit(Xtr, ytr)
    early_proba = early_pipe.predict_proba(Xte)[:, 1]
    early_oof = cross_val_predict(
        _calibrate_pipeline(early_base, best_cal_method, cv=3), Xtr, ytr, cv=cv5, method="predict_proba"
    )[:, 1]
    early_th_profit = best_threshold(ytr, early_oof)

    ablation = {
        "with_PageValues": {
            "roc_auc": float(roc_auc_score(yte, bp)),
            "pr_auc": float(average_precision_score(yte, bp)),
            "brier": float(brier_score_loss(yte, bp)),
        },
        "without_PageValues": {
            "roc_auc": float(roc_auc_score(yte, early_proba)),
            "pr_auc": float(average_precision_score(yte, early_proba)),
            "brier": float(brier_score_loss(yte, early_proba)),
        },
    }

    # Permutation importance on RAW columns
    pi = permutation_importance(
        best, Xte, yte, scoring="average_precision", n_repeats=8 if full_run else 3, random_state=config.RANDOM_STATE, n_jobs=1
    )
    perm = pd.DataFrame({"feature": Xte.columns, "importance": pi.importances_mean, "std": pi.importances_std}).sort_values(
        "importance", ascending=False
    )
    perm.to_csv(config.REPORT_DIR / "permutation_importance.csv", index=False)

    # Model-native importance
    clf_inner = _unwrap_clf(best.named_steps["clf"])
    names = best.named_steps["prep"].get_feature_names_out()
    native = None
    if isinstance(clf_inner, CatBoostNative):
        native = pd.DataFrame(
            {"feature": clf_inner.model_.feature_names_, "importance": clf_inner.model_.get_feature_importance()}
        )
    elif hasattr(clf_inner, "feature_importances_"):
        native = pd.DataFrame({"feature": names, "importance": clf_inner.feature_importances_})
    elif hasattr(clf_inner, "coef_"):
        native = pd.DataFrame({"feature": names, "importance": np.abs(clf_inner.coef_[0])})
    if native is not None:
        native.sort_values("importance", ascending=False).to_csv(config.REPORT_DIR / "native_importance.csv", index=False)

    baseline = {
        c: (float(X[c].median()) if c in config.RAW_NUMERIC_COLS or c == "Weekend" else str(X[c].mode()[0]))
        for c in config.RAW_FEATURE_COLS
    }
    meta = {
        "best_model": best_name,
        "best_single_model": best_single,
        "calibration_method": best_cal_method,
        "best_params": best_params.get(best_name, {}),
        "threshold_profit": th_profit,
        "threshold_f1": th_f1,
        "early_session_threshold_profit": early_th_profit,
        "business_assumptions": {
            "value": config.VALUE_PER_CONVERSION,
            "cost": config.COST_PER_INTERVENTION,
            "success": config.NUDGE_SUCCESS_RATE,
        },
        "test_metrics": final,
        "early_session_test_metrics": metrics_at(yte, early_proba, early_th_profit),
        "confusion_matrix_profit_threshold": cm,
        "majority_class_accuracy": base_acc,
        "pagevalues_ablation": ablation,
        "calibration_oof": cal_df.to_dict("records"),
        "baseline_session": baseline,
        "n_train": len(Xtr),
        "n_test": len(Xte),
        "training_date": datetime.now(timezone.utc).isoformat(),
        "data_hash": _file_sha256(config.DATA_PATH) if config.DATA_PATH.exists() else "",
        "library_versions": _library_versions(),
        "xgboost_available": True,
    }
    joblib.dump(best, config.MODEL_DIR / "best_model.joblib")
    joblib.dump(early_pipe, config.MODEL_DIR / "early_session_model.joblib")
    (config.MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2, default=float))
    pd.DataFrame({"y_true": ytr.values, "proba": oof, "early_proba": early_oof}).to_csv(
        config.REPORT_DIR / "oof_predictions.csv", index=False
    )
    pd.DataFrame({"y_true": yte.values, "proba": bp, "early_proba": early_proba}).to_csv(
        config.REPORT_DIR / "test_predictions.csv", index=False
    )
    Xte.assign(**{t: yte.values, "proba": bp, "early_proba": early_proba}).to_csv(
        config.REPORT_DIR / "test_sessions_scored.csv", index=False
    )
    Xtr.sample(min(1500, len(Xtr)), random_state=config.RANDOM_STATE).to_csv(
        config.REPORT_DIR / "background_sample.csv", index=False
    )

    _plots(comp, test_proba, yte, bp, th_profit, cm, perm, oof, ytr, oof_map, early_proba)
    log_experiment_run(meta, log_path=config.REPORT_DIR / "experiment_runs.jsonl")
    if full_run:
        log_mlflow_run(meta, comp, best, Xte.head(5))
    return meta


def _plots(comp, test_proba, yte, bp, th, cm, perm, oof, ytr, oof_map, early_proba):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    plot_keys = [k for k in test_proba if k not in ("Majority Dummy",)]
    for name in plot_keys:
        p = test_proba[name]
        fpr, tpr, _ = roc_curve(yte, p)
        ax[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(yte, p):.3f})")
        pr, rc, _ = precision_recall_curve(yte, p)
        ax[1].plot(rc, pr, label=f"{name} ({average_precision_score(yte, p):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(title="ROC curves (test)", xlabel="FPR", ylabel="TPR")
    ax[0].legend(fontsize=7)
    ax[1].axhline(yte.mean(), c="k", ls="--", lw=0.8)
    ax[1].set(title="Precision-Recall curves (test)", xlabel="Recall", ylabel="Precision")
    ax[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "model_01_roc_pr.png", dpi=130)
    plt.close()

    plt.figure(figsize=(4.2, 3.6))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(
                j, i, cm[i][j], ha="center", va="center", fontsize=13, color="white" if cm[i][j] > np.max(cm) / 2 else "black"
            )
    plt.xticks([0, 1], ["No buy", "Buy"])
    plt.yticks([0, 1], ["No buy", "Buy"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion matrix @ threshold {th:.2f}")
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "model_02_confusion.png", dpi=130)
    plt.close()

    c = profit_curve(ytr, oof)
    plt.figure(figsize=(6, 3.6))
    plt.plot(c["threshold"], c["profit"])
    plt.axvline(th, c="r", ls="--", label=f"chosen {th:.2f}")
    plt.title("Expected profit vs threshold (train OOF)")
    plt.xlabel("Threshold")
    plt.ylabel("Profit (currency units)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "model_03_profit_curve.png", dpi=130)
    plt.close()

    top = perm.head(12).iloc[::-1]
    plt.figure(figsize=(6, 4.2))
    plt.barh(top["feature"], top["importance"], xerr=top["std"], color="#2563eb")
    plt.title("Permutation importance (drop in PR-AUC)")
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "model_04_permutation_importance.png", dpi=130)
    plt.close()

    # Calibration reliability diagram (OOF train + held-out test)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for label, p_oof in oof_map.items():
        prob_true, prob_pred = calibration_curve(ytr, p_oof, n_bins=10, strategy="quantile")
        ax[0].plot(prob_pred, prob_true, marker="o", label=f"{label} (Brier={brier_score_loss(ytr, p_oof):.4f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(title="Reliability diagram (Train OOF)", xlabel="Mean predicted probability", ylabel="Observed fraction positive")
    ax[0].legend(fontsize=8)

    prob_true_te, prob_pred_te = calibration_curve(yte, bp, n_bins=10, strategy="quantile")
    ax[1].plot(
        prob_pred_te, prob_true_te, marker="o", color="#16a34a", label=f"Full calibrated (Brier={brier_score_loss(yte, bp):.4f})"
    )
    prob_true_e, prob_pred_e = calibration_curve(yte, early_proba, n_bins=10, strategy="quantile")
    ax[1].plot(
        prob_pred_e,
        prob_true_e,
        marker="s",
        color="#ea580c",
        label=f"Early-session (Brier={brier_score_loss(yte, early_proba):.4f})",
    )
    ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[1].set(title="Reliability diagram (Test set)", xlabel="Mean predicted probability", ylabel="Observed fraction positive")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "model_05_calibration.png", dpi=130)
    plt.close()
