"""Step 4 - behavioural feature engineering and CV ablation (runs inside the sklearn Pipeline)."""

import logging
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config

logger = logging.getLogger(__name__)
MONTH_MAP = {"Feb": 2, "Mar": 3, "May": 5, "June": 6, "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return pd.Series(np.where(b > 0, a / b.where(b > 0, 1), 0.0), index=a.index)


def _to_cat_str(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)) and float(val).is_integer():
        return str(int(val))
    return str(val)


def add_features(df: pd.DataFrame, include_experimental: str = "none") -> pd.DataFrame:
    """Create intent-oriented ratios, flags, and interactions; cast int-coded IDs to categories."""
    d = df.copy()
    pages = d["Administrative"] + d["Informational"] + d["ProductRelated"]
    dur = d["Administrative_Duration"] + d["Informational_Duration"] + d["ProductRelated_Duration"]
    d["TotalPages"] = pages
    d["TotalDuration"] = dur
    d["AvgTimePerPage"] = _safe_div(dur, pages)
    d["ProductPageShare"] = _safe_div(d["ProductRelated"], pages)
    d["ProductTimeShare"] = _safe_div(d["ProductRelated_Duration"], dur)
    d["AvgTimePerProductPage"] = _safe_div(d["ProductRelated_Duration"], d["ProductRelated"])
    d["ExitBounceGap"] = d["ExitRates"] - d["BounceRates"]
    pv = d["PageValues"].fillna(0)
    d["HasPageValue"] = (pv > 0).astype(int)
    d["IsReturning"] = (d["VisitorType"] == "Returning_Visitor").astype(int)
    d["ProductExitInteraction"] = d["ProductRelated"].fillna(0) * d["ExitRates"].fillna(0)
    d["PageValueXProducts"] = pv * d["ProductRelated"].fillna(0)
    d["ValuePerExit"] = pv / (d["ExitRates"].fillna(0) + 0.01)
    d["Weekend"] = pd.to_numeric(d["Weekend"], errors="coerce")

    if include_experimental == "bins":
        d["ProductDepthBin"] = pd.cut(
            d["ProductRelated"].fillna(0), [-1, 5, 10, 20, 40, 80, 1_000_000], labels=[0, 1, 2, 3, 4, 5]
        ).astype(float)
    elif include_experimental == "cyclical_month":
        mnum = d["Month"].astype(str).map(MONTH_MAP).fillna(6).astype(float)
        d["MonthSin"] = np.sin(2 * np.pi * mnum / 12.0)
        d["MonthCos"] = np.cos(2 * np.pi * mnum / 12.0)

    for c in config.CATEGORICAL_COLS:
        d[c] = d[c].map(_to_cat_str).astype(object)
    return d


class FoldCatEncoder(BaseEstimator, TransformerMixin):
    """Leak-free smoothed target + frequency encoder fitted strictly inside CV folds."""

    def __init__(self, cols: Tuple[str, ...] = ("TrafficType", "Region"), smoothing: float = 20.0):
        self.cols = cols
        self.smoothing = smoothing

    def fit(self, X, y=None):
        self.prior_ = float(np.mean(y))
        self.te_maps_: dict = {}
        self.fe_maps_: dict = {}
        n = max(len(X), 1)
        for c in self.cols:
            s = pd.Series(X[c]).astype(str)
            self.fe_maps_[c] = (s.value_counts() / n).to_dict()
            df_tmp = pd.DataFrame({"k": s.values, "y": np.asarray(y)})
            agg = df_tmp.groupby("k")["y"].agg(["count", "sum"])
            te = (agg["sum"] + self.smoothing * self.prior_) / (agg["count"] + self.smoothing)
            self.te_maps_[c] = te.to_dict()
        return self

    def transform(self, X):
        out = pd.DataFrame(index=X.index)
        for c in self.cols:
            s = pd.Series(X[c]).astype(str)
            out[f"{c}_freq"] = s.map(self.fe_maps_[c]).fillna(0.0).astype(float)
            out[f"{c}_te"] = s.map(self.te_maps_[c]).fillna(self.prior_).astype(float)
        return out.values

    def get_feature_names_out(self, input_features=None):
        names = []
        for c in self.cols:
            names.extend([f"{c}_freq", f"{c}_te"])
        return np.array(names)


def run_feature_ablation(Xtr: pd.DataFrame, ytr: pd.Series) -> pd.DataFrame:
    """Evaluate feature groups and candidate features on training CV only (no test leakage)."""
    from xgboost import XGBClassifier
    from src.preprocessing import safe_log1p

    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    base_drop = ("ProductExitInteraction", "PageValueXProducts", "ValuePerExit")

    experiments = [
        ("Original baseline (all raw + Phase0 eng)", base_drop, True, "none", False, "reference"),
        (
            "Drop ratios",
            base_drop + ("AvgTimePerPage", "ProductPageShare", "ProductTimeShare", "AvgTimePerProductPage"),
            True,
            "none",
            False,
            "ablation",
        ),
        (
            "Drop totals + ExitBounceGap",
            base_drop + ("TotalPages", "TotalDuration", "ExitBounceGap"),
            True,
            "none",
            False,
            "ablation",
        ),
        ("Drop binary flags", base_drop + ("HasPageValue", "IsReturning"), True, "none", False, "ablation"),
        ("Drop all engineered features", tuple(config.ENGINEERED_COLS), True, "none", False, "ablation"),
        ("Drop log1p transform", base_drop, False, "none", False, "ablation"),
        ("Drop Weekend + SpecialDay", base_drop + config.LOW_VALUE_COLS, True, "none", False, "keep (pruned noise)"),
        ("Add interactions only", config.LOW_VALUE_COLS, True, "none", False, "keep (adopted)"),
        ("Add depth bins (to baseline)", base_drop + config.LOW_VALUE_COLS, True, "bins", False, "reject (negligible)"),
        (
            "Add cyclical month (to baseline)",
            base_drop + config.LOW_VALUE_COLS,
            True,
            "cyclical_month",
            False,
            "reject (negligible)",
        ),
        ("Add fold TE+FE (TrafficType, Region)", base_drop + config.LOW_VALUE_COLS, True, "none", True, "reject (hurts XGB CV)"),
        ("Final selected (Drop Wk+SD + interactions)", config.LOW_VALUE_COLS, True, "none", False, "selected"),
    ]

    rows = []
    for label, drop, use_log, exp_mode, use_fenc, decision in experiments:
        log_cols = [c for c in config.LOG_COLS if c not in drop]
        plain = [c for c in config.PLAIN_NUMERIC_COLS if c not in drop]
        if exp_mode == "bins":
            plain = plain + ["ProductDepthBin"]
        elif exp_mode == "cyclical_month":
            plain = plain + ["MonthSin", "MonthCos"]
        cats = [c for c in config.CATEGORICAL_COLS if c not in drop]
        if not use_log:
            plain = log_cols + plain
            log_cols = []
        transformers = []
        if log_cols:
            transformers.append(
                (
                    "log",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median")),
                            ("log1p", FunctionTransformer(safe_log1p, feature_names_out="one-to-one")),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    log_cols,
                )
            )
        if plain:
            transformers.append(
                (
                    "num",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median")),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    plain,
                )
            )
        if cats:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    cats,
                )
            )
        if use_fenc:
            transformers.append(("fenc", FoldCatEncoder(), ["TrafficType", "Region"]))
        prep = ColumnTransformer(transformers, sparse_threshold=0, verbose_feature_names_out=False)

        xgb = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        )
        lr = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5)
        p_xgb = Pipeline(
            [
                ("features", FunctionTransformer(add_features, kw_args={"include_experimental": exp_mode}, validate=False)),
                ("prep", prep),
                ("clf", xgb),
            ]
        )
        p_lr = Pipeline(
            [
                ("features", FunctionTransformer(add_features, kw_args={"include_experimental": exp_mode}, validate=False)),
                ("prep", prep),
                ("clf", lr),
            ]
        )

        r_xgb = cross_validate(p_xgb, Xtr, ytr, cv=cv, scoring={"pr": "average_precision", "roc": "roc_auc"})
        r_lr = cross_validate(p_lr, Xtr, ytr, cv=cv, scoring={"pr": "average_precision", "roc": "roc_auc"})
        rows.append(
            {
                "experiment": label,
                "xgb_cv_pr_auc": float(r_xgb["test_pr"].mean()),
                "xgb_cv_roc_auc": float(r_xgb["test_roc"].mean()),
                "lr_cv_pr_auc": float(r_lr["test_pr"].mean()),
                "lr_cv_roc_auc": float(r_lr["test_roc"].mean()),
                "decision": decision,
            }
        )

    abl_df = pd.DataFrame(rows)
    base_xgb = float(abl_df.loc[0, "xgb_cv_pr_auc"])
    base_lr = float(abl_df.loc[0, "lr_cv_pr_auc"])
    abl_df["xgb_delta_pr_auc"] = (abl_df["xgb_cv_pr_auc"] - base_xgb).round(4)
    abl_df["lr_delta_pr_auc"] = (abl_df["lr_cv_pr_auc"] - base_lr).round(4)
    abl_df = abl_df.round(4)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    abl_df.to_csv(config.REPORT_DIR / "feature_ablation.csv", index=False)
    logger.info("Feature ablation saved to %s", config.REPORT_DIR / "feature_ablation.csv")
    return abl_df
