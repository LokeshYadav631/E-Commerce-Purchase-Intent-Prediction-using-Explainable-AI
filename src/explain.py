"""Step 7 - Explainable AI: SHAP (global, dependence, interaction, local), LIME + stability,
counterfactuals, consistency checks, and occlusion fallback."""

import json
import logging
from typing import Callable, Optional, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV

from src import config

logger = logging.getLogger(__name__)

try:
    import shap

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
try:
    from lime.lime_tabular import LimeTabularExplainer

    HAS_LIME = True
except ImportError:
    HAS_LIME = False

ACTIONABLE_FEATURES = [
    "ProductRelated",
    "ProductRelated_Duration",
    "ExitRates",
    "BounceRates",
    "PageValues",
    "Administrative",
]
FIXED_FEATURES = [c for c in config.RAW_FEATURE_COLS if c not in ACTIONABLE_FEATURES]


def load_artifacts() -> Tuple[object, dict]:
    pipe = joblib.load(config.MODEL_DIR / "best_model.joblib")
    meta = json.loads((config.MODEL_DIR / "metadata.json").read_text())
    return pipe, meta


def _transform_df(pipe, X: pd.DataFrame):
    """Apply feature engineering and preprocessing, preserving DataFrame when prep outputs pandas."""
    Xt = pipe.named_steps["prep"].transform(pipe.named_steps["features"].transform(X))
    names = pipe.named_steps["prep"].get_feature_names_out()
    return Xt, names


def transform(pipe, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Raw sessions -> model matrix (dense array) + feature names."""
    Xt, names = _transform_df(pipe, X)
    return np.asarray(Xt), names


def _pos(sv):
    """SHAP returns different shapes across versions; normalise to (n, n_features) for class 1."""
    if isinstance(sv, list):
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


def _single_estimator_shap_fn(est, background_t):
    kind = type(est).__name__
    if kind == "CatBoostNative":
        ex = shap.TreeExplainer(est.model_)
        return lambda X: _pos(ex.shap_values(est._ensure_df(X)))
    if kind in ("RandomForestClassifier", "XGBClassifier", "LGBMClassifier"):
        ex = shap.TreeExplainer(est)
        return lambda X: _pos(ex.shap_values(np.asarray(X)))
    if kind == "LogisticRegression":
        ex = shap.LinearExplainer(est, np.asarray(background_t))
        return lambda X: _pos(ex.shap_values(np.asarray(X)))
    bg_arr = np.asarray(background_t)
    ex = shap.Explainer(lambda X: est.predict_proba(X)[:, 1], shap.sample(bg_arr, min(100, len(bg_arr))))
    return lambda X: np.asarray(ex(np.asarray(X)).values)


def make_shap_fn(pipe, background_t) -> Callable[[np.ndarray], np.ndarray]:
    """Pick the right SHAP explainer (handles CalibratedClassifierCV and CatBoostNative cleanly)."""
    clf = pipe.named_steps["clf"]
    if isinstance(clf, CalibratedClassifierCV):
        fns = [_single_estimator_shap_fn(cc.estimator, background_t) for cc in clf.calibrated_classifiers_]
        return lambda X: np.mean([fn(X) for fn in fns], axis=0)
    return _single_estimator_shap_fn(clf, background_t)


def shap_local(pipe, shap_fn, row: pd.DataFrame, top_k: int = 8) -> pd.DataFrame:
    Xt_obj, names = _transform_df(pipe, row)
    sv = shap_fn(Xt_obj)[0]
    vals = Xt_obj.iloc[0].tolist() if isinstance(Xt_obj, pd.DataFrame) else np.asarray(Xt_obj)[0].tolist()
    df = pd.DataFrame({"feature": names, "value": vals, "contribution": sv})
    return df.reindex(df["contribution"].abs().sort_values(ascending=False).index).head(top_k).reset_index(drop=True)


def occlusion_local(pipe, row: pd.DataFrame, baseline: dict, top_k: int = 8) -> pd.DataFrame:
    """Model-agnostic 'what-if': swap one raw field at a time for the typical-session value."""
    p0 = float(pipe.predict_proba(row)[0, 1])
    variants = pd.concat([row] * len(config.RAW_FEATURE_COLS), ignore_index=True)
    num_cols = config.RAW_NUMERIC_COLS + ["Weekend"]
    variants[num_cols] = variants[num_cols].astype(float)
    variants[config.CATEGORICAL_COLS] = variants[config.CATEGORICAL_COLS].astype(str)
    for i, col in enumerate(config.RAW_FEATURE_COLS):
        variants.loc[i, col] = baseline[col]
    p_alt = pipe.predict_proba(variants)[:, 1]
    df = pd.DataFrame(
        {
            "feature": config.RAW_FEATURE_COLS,
            "value": [row.iloc[0][c] for c in config.RAW_FEATURE_COLS],
            "contribution": p0 - p_alt,
        }
    )
    return df.reindex(df["contribution"].abs().sort_values(ascending=False).index).head(top_k).reset_index(drop=True)


def lime_local(
    pipe, row: pd.DataFrame, background: pd.DataFrame, num_features: int = 8, seed: int = config.RANDOM_STATE
) -> pd.DataFrame:
    """LIME explanation handling both numeric matrices and DataFrames with native string categories."""
    if not HAS_LIME:
        raise ImportError("lime is not installed: pip install lime")
    Xb_obj, names = _transform_df(pipe, background)
    xr_obj, _ = _transform_df(pipe, row)

    if isinstance(Xb_obj, pd.DataFrame):
        Xb_df = Xb_obj.copy()
        xr_df = xr_obj.copy()
        cat_cols = [c for c in Xb_df.columns if Xb_df[c].dtype == object or str(Xb_df[c].dtype).startswith("str")]
        cat_idx = [list(names).index(c) for c in cat_cols]
        cat_maps = {}
        cat_names = {}
        for c, idx in zip(cat_cols, cat_idx):
            cats = sorted(Xb_df[c].astype(str).unique().tolist())
            for v in xr_df[c].astype(str):
                if v not in cats:
                    cats.append(v)
            cat_maps[c] = {v: i for i, v in enumerate(cats)}
            cat_names[idx] = cats
            Xb_df[c] = Xb_df[c].astype(str).map(cat_maps[c]).astype(int)
            xr_df[c] = xr_df[c].astype(str).map(cat_maps[c]).astype(int)
        Xb_num = Xb_df.to_numpy(dtype=float)
        xr_num = xr_df.to_numpy(dtype=float)

        def predict_fn(arr: np.ndarray) -> np.ndarray:
            df_p = pd.DataFrame(arr, columns=list(names))
            for c, idx in zip(cat_cols, cat_idx):
                inv = cat_names[idx]
                df_p[c] = df_p[c].round().clip(0, len(inv) - 1).astype(int).map(lambda k: inv[k])
            for c in names:
                if c not in cat_cols:
                    df_p[c] = df_p[c].astype(float)
            return pipe.named_steps["clf"].predict_proba(df_p)

        ex = LimeTabularExplainer(
            Xb_num,
            feature_names=list(names),
            class_names=["No purchase", "Purchase"],
            categorical_features=cat_idx,
            categorical_names=cat_names,
            mode="classification",
            discretize_continuous=True,
            random_state=seed,
        )
        exp = ex.explain_instance(xr_num[0], predict_fn, num_features=num_features)
    else:
        Xb = np.asarray(Xb_obj, dtype=float)
        xr = np.asarray(xr_obj, dtype=float)
        ex = LimeTabularExplainer(
            Xb,
            feature_names=list(names),
            class_names=["No purchase", "Purchase"],
            mode="classification",
            discretize_continuous=True,
            random_state=seed,
        )
        exp = ex.explain_instance(xr[0], pipe.named_steps["clf"].predict_proba, num_features=num_features)

    return pd.DataFrame(exp.as_list(), columns=["rule", "weight"])


def _extract_lime_feature(rule: str, feature_names: list[str]) -> str:
    for f in sorted(feature_names, key=len, reverse=True):
        if f in rule:
            return f
    return rule.split()[0]


def counterfactual_local(pipe, row: pd.DataFrame, threshold: float) -> dict:
    """Find minimal realistic changes to actionable features that flip a non-buying session >= threshold.

    Fixed features (Month, VisitorType, Weekend, OperatingSystems, Browser, Region, TrafficType, SpecialDay)
    are never modified.
    """
    base_prob = float(pipe.predict_proba(row)[0, 1])
    if base_prob >= threshold:
        return {
            "already_above_threshold": True,
            "achievable": True,
            "original_probability": base_prob,
            "new_probability": base_prob,
            "changes": [],
            "fixed_features": FIXED_FEATURES,
        }

    r0 = row.iloc[0].to_dict()
    candidates = []

    # Single-feature and realistic coordinated grid of actionable nudges
    pv_targets = [v for v in (3.5, 6.0, 10.0, 18.0, 30.0, 50.0) if v > float(r0["PageValues"])]
    pr_targets = [
        v
        for v in (max(5, int(r0["ProductRelated"]) + 5), max(15, int(r0["ProductRelated"]) + 15), 30, 50, 80)
        if v > float(r0["ProductRelated"])
    ]
    exit_targets = [v for v in (round(float(r0["ExitRates"]) * 0.5, 4), 0.02, 0.01, 0.005) if v < float(r0["ExitRates"])]

    # 1. Single actionable feature changes
    for pv in pv_targets:
        c = dict(r0)
        c["PageValues"] = pv
        candidates.append(([("PageValues", r0["PageValues"], pv)], c, abs(pv - float(r0["PageValues"])) / 40.0))
    for pr in pr_targets:
        c = dict(r0)
        ratio = pr / max(float(r0["ProductRelated"]), 1.0)
        c["ProductRelated"] = pr
        c["ProductRelated_Duration"] = round(max(float(r0["ProductRelated_Duration"]) * ratio, pr * 25.0), 1)
        candidates.append(
            (
                [
                    ("ProductRelated", r0["ProductRelated"], pr),
                    ("ProductRelated_Duration", round(float(r0["ProductRelated_Duration"]), 1), c["ProductRelated_Duration"]),
                ],
                c,
                abs(pr - float(r0["ProductRelated"])) / 40.0 + 0.1,
            )
        )
    for ex in exit_targets:
        c = dict(r0)
        c["ExitRates"] = ex
        c["BounceRates"] = min(float(r0["BounceRates"]), ex)
        candidates.append(([("ExitRates", round(float(r0["ExitRates"]), 4), ex)], c, abs(float(r0["ExitRates"]) - ex) / 0.05))

    # 2. Coordinated 2-feature actionable nudges (e.g. reach checkout page + lower exit rate / browse deeper)
    for pv in pv_targets[:4]:
        for ex in exit_targets[:3]:
            c = dict(r0)
            c["PageValues"] = pv
            c["ExitRates"] = ex
            c["BounceRates"] = min(float(r0["BounceRates"]), ex)
            cost = abs(pv - float(r0["PageValues"])) / 40.0 + abs(float(r0["ExitRates"]) - ex) / 0.05 + 0.15
            candidates.append(
                ([("PageValues", r0["PageValues"], pv), ("ExitRates", round(float(r0["ExitRates"]), 4), ex)], c, cost)
            )
        for pr in pr_targets[:3]:
            c = dict(r0)
            c["PageValues"] = pv
            c["ProductRelated"] = pr
            c["ProductRelated_Duration"] = round(max(float(r0["ProductRelated_Duration"]), pr * 25.0), 1)
            cost = abs(pv - float(r0["PageValues"])) / 40.0 + abs(pr - float(r0["ProductRelated"])) / 40.0 + 0.15
            candidates.append(([("PageValues", r0["PageValues"], pv), ("ProductRelated", r0["ProductRelated"], pr)], c, cost))

    if not candidates:
        return {
            "already_above_threshold": False,
            "achievable": False,
            "original_probability": base_prob,
            "new_probability": base_prob,
            "changes": [],
            "fixed_features": FIXED_FEATURES,
        }

    df_cand = pd.DataFrame([cand[1] for cand in candidates])[config.RAW_FEATURE_COLS]
    probs = pipe.predict_proba(df_cand)[:, 1]
    passing = [(i, float(probs[i]), candidates[i][2]) for i in range(len(candidates)) if probs[i] >= threshold]
    if not passing:
        best_i = int(np.argmax(probs))
        return {
            "already_above_threshold": False,
            "achievable": False,
            "original_probability": base_prob,
            "new_probability": float(probs[best_i]),
            "changes": [{"feature": f, "from": a, "to": b} for f, a, b in candidates[best_i][0]],
            "fixed_features": FIXED_FEATURES,
        }

    best_i, best_p, _ = min(passing, key=lambda x: x[2])
    return {
        "already_above_threshold": False,
        "achievable": True,
        "original_probability": base_prob,
        "new_probability": best_p,
        "changes": [{"feature": f, "from": a, "to": b} for f, a, b in candidates[best_i][0]],
        "fixed_features": FIXED_FEATURES,
    }


def _bar(df: pd.DataFrame, title: str, fname: str, label_col: str = "feature") -> None:
    d = df.iloc[::-1]
    plt.figure(figsize=(6.4, 3.8))
    plt.barh(d[label_col], d["contribution"], color=np.where(d["contribution"] >= 0, "#16a34a", "#dc2626"))
    plt.axvline(0, c="k", lw=0.8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / fname, dpi=130)
    plt.close()


def _plain_english_local(loc_df: pd.DataFrame, prob: float, actual: int, tag: str) -> str:
    pos = loc_df[loc_df["contribution"] > 0].head(2)["feature"].tolist()
    neg = loc_df[loc_df["contribution"] < 0].head(2)["feature"].tolist()
    outcome = "purchased" if actual == 1 else "did not purchase"
    return (
        f"{tag.upper()} (p={prob:.1%}, actually {outcome}): pushed upward mainly by {', '.join(pos) or 'none'}, "
        f"while {', '.join(neg) or 'none'} pulled probability downward."
    )


def generate_global_explanations() -> None:
    """Generates global SHAP (bar, beeswarm, top-5 dependence, top-pair interaction),
    local SHAP (TP, TN, FP, FN), LIME agreement & stability, consistency check, and counterfactual sample."""
    pipe, meta = load_artifacts()
    test = pd.read_csv(config.REPORT_DIR / "test_sessions_scored.csv")
    bg = pd.read_csv(config.REPORT_DIR / "background_sample.csv")
    X = test[config.RAW_FEATURE_COLS]
    th = float(meta["threshold_profit"])

    fn: Optional[Callable] = None
    shap_imp = None
    names = None
    if HAS_SHAP:
        bg_t_obj, names = _transform_df(pipe, bg)
        fn = make_shap_fn(pipe, bg_t_obj)
        Xs = X.sample(min(1000, len(X)), random_state=config.RANDOM_STATE)
        Xs_t_obj, _ = _transform_df(pipe, Xs)
        sv = fn(Xs_t_obj)
        if isinstance(Xs_t_obj, pd.DataFrame):
            Xs_num_df = Xs_t_obj.copy()
            for c in Xs_num_df.columns:
                if Xs_num_df[c].dtype == object or str(Xs_num_df[c].dtype).startswith("str"):
                    Xs_num_df[c] = pd.factorize(Xs_num_df[c])[0]
            Xs_num = Xs_num_df.to_numpy(dtype=float)
        else:
            Xs_num = np.asarray(Xs_t_obj, dtype=float)

        shap_imp = (
            pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(0)})
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )
        shap_imp.to_csv(config.REPORT_DIR / "shap_global_importance.csv", index=False)

        shap.summary_plot(sv, Xs_num, feature_names=list(names), show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(config.FIG_DIR / "xai_01_shap_beeswarm.png", dpi=130)
        plt.close()

        shap.summary_plot(sv, Xs_num, feature_names=list(names), plot_type="bar", show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(config.FIG_DIR / "xai_02_shap_bar.png", dpi=130)
        plt.close()

        # Top-5 SHAP dependence plots
        top5 = [f for f in shap_imp["feature"].tolist() if f not in config.CATEGORICAL_COLS][:5]
        fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
        name_list = list(names)
        for ax, feat in zip(axes.ravel(), top5):
            j = name_list.index(feat)
            other = name_list.index(top5[1] if feat == top5[0] else top5[0])
            sc = ax.scatter(Xs_num[:, j], sv[:, j], c=Xs_num[:, other], cmap="coolwarm", s=10, alpha=0.65)
            ax.axhline(0, color="grey", lw=0.8, ls="--")
            ax.set_title(f"SHAP dependence: {feat}")
            ax.set_xlabel(feat)
            ax.set_ylabel("SHAP value")
            fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        axes.ravel()[-1].axis("off")
        plt.tight_layout()
        plt.savefig(config.FIG_DIR / "xai_05_shap_dependence_top5.png", dpi=130)
        plt.close()

        # SHAP interaction values for top pair (if TreeExplainer supports it)
        clf_inner = pipe.named_steps["clf"]
        if isinstance(clf_inner, CalibratedClassifierCV):
            clf_inner = clf_inner.calibrated_classifiers_[0].estimator
        if type(clf_inner).__name__ == "CatBoostNative":
            ex_int = shap.TreeExplainer(clf_inner.model_)
            sub_X = Xs_t_obj.iloc[:250] if isinstance(Xs_t_obj, pd.DataFrame) else Xs_t_obj[:250]
            iv = np.asarray(ex_int.shap_interaction_values(sub_X))
            mean_abs_int = np.abs(iv).mean(axis=0)
            np.fill_diagonal(mean_abs_int, 0.0)
            i_max, j_max = np.unravel_index(np.argmax(mean_abs_int), mean_abs_int.shape)
            f1, f2 = name_list[i_max], name_list[j_max]
            plt.figure(figsize=(6.5, 4.3))
            x_vals = Xs_num[:250, i_max]
            c_vals = Xs_num[:250, j_max]
            plt.scatter(x_vals, iv[:, i_max, j_max], c=c_vals, cmap="viridis", s=18, alpha=0.75)
            plt.colorbar(label=f2)
            plt.axhline(0, color="k", lw=0.8, ls="--")
            plt.title(f"SHAP interaction values: {f1} x {f2}")
            plt.xlabel(f1)
            plt.ylabel(f"Interaction SHAP ({f1}, {f2})")
            plt.tight_layout()
            plt.savefig(config.FIG_DIR / "xai_06_shap_interaction_top_pair.png", dpi=130)
            plt.close()
        logger.info("SHAP global, dependence, and interaction plots saved")

    # Local examples: TP, TN, FP, FN + backward-compatible high/borderline/low keys
    y_true = test[config.TARGET]
    pred = (test["proba"] >= th).astype(int)
    tp_pool = test[(y_true == 1) & (pred == 1)].sort_values("proba", ascending=False)
    tn_pool = test[(y_true == 0) & (pred == 0)].sort_values("proba", ascending=True)
    fp_pool = test[(y_true == 0) & (pred == 1)].sort_values("proba", ascending=False)
    fn_pool = test[(y_true == 1) & (pred == 0)].sort_values("proba", ascending=True)

    order = test["proba"].sort_values()
    picks = {
        "tp": tp_pool.index[0] if len(tp_pool) else order.index[-1],
        "tn": tn_pool.index[0] if len(tn_pool) else order.index[0],
        "fp": fp_pool.index[0] if len(fp_pool) else order.index[-1],
        "fn": fn_pool.index[0] if len(fn_pool) else order.index[0],
        "high_probability": order.index[-1],
        "borderline": (order - th).abs().idxmin(),
        "low_probability": order.index[0],
    }

    out = {}
    lime_vs_shap = []
    for tag, idx in picks.items():
        row = X.loc[[idx]].reset_index(drop=True)
        loc = (
            shap_local(pipe, fn, row, top_k=10)
            if fn is not None
            else occlusion_local(pipe, row, meta["baseline_session"], top_k=10)
        )
        p_val = float(test.loc[idx, "proba"])
        act_val = int(test.loc[idx, config.TARGET])
        out[tag] = {
            "probability": p_val,
            "actual": act_val,
            "predicted": int(p_val >= th),
            "method": "SHAP" if fn is not None else "occlusion",
            "summary": _plain_english_local(loc, p_val, act_val, tag),
            "top_drivers": loc.head(8).round(4).to_dict("records"),
        }
        fname = f"xai_07_local_{tag}.png" if tag in ("tp", "tn", "fp", "fn") else f"xai_03_local_{tag}.png"
        _bar(loc.head(8), f"{tag.upper().replace('_', ' ')} session (p={p_val:.2f}, actual={act_val})", fname)

        if HAS_LIME and HAS_SHAP and names is not None and tag in ("tp", "tn", "fp", "fn"):
            lime_df = lime_local(pipe, row, bg, num_features=len(names), seed=config.RANDOM_STATE)
            lime_df["feat"] = lime_df["rule"].map(lambda r: _extract_lime_feature(r, list(names)))
            lime_agg = lime_df.groupby("feat")["weight"].sum()
            shap_full = shap_local(pipe, fn, row, top_k=len(names)).set_index("feature")["contribution"]
            common = [f for f in shap_full.index if f in lime_agg.index]
            rho, pval = (
                stats.spearmanr(shap_full.loc[common].abs(), lime_agg.loc[common].abs()) if len(common) > 3 else (0.0, 1.0)
            )
            lime_vs_shap.append({"case": tag, "spearman_abs_corr": round(float(rho), 4), "p_value": round(float(pval), 4)})

    (config.REPORT_DIR / "sample_local_explanations.json").write_text(json.dumps(out, indent=2, default=str))

    # LIME sample + LIME multi-seed stability + SHAP vs Permutation consistency
    consistency = {"lime_vs_shap_local": lime_vs_shap}
    if HAS_LIME and names is not None:
        high_row = X.loc[[picks["tp"]]].reset_index(drop=True)
        lime_df = lime_local(pipe, high_row, bg, num_features=8)
        (config.REPORT_DIR / "sample_lime_explanation.json").write_text(
            json.dumps(
                {"probability": float(test.loc[picks["tp"], "proba"]), "rules": lime_df.round(4).to_dict("records")}, indent=2
            )
        )
        _bar(
            lime_df.rename(columns={"rule": "feature", "weight": "contribution"}),
            f"LIME local explanation (p={test.loc[picks['tp'], 'proba']:.2f})",
            "xai_04_lime_sample.png",
        )

        # LIME stability across 5 seeds on the borderline session
        b_row = X.loc[[picks["borderline"]]].reset_index(drop=True)
        seed_maps = []
        for s in (1, 2, 3, 4, 5):
            ld = lime_local(pipe, b_row, bg, num_features=12, seed=s)
            ld["feat"] = ld["rule"].map(lambda r: _extract_lime_feature(r, list(names)))
            seed_maps.append(ld.groupby("feat")["weight"].sum().abs().sort_values(ascending=False).head(5).index.tolist())
        base_top5 = set(seed_maps[0])
        jaccards = [len(base_top5 & set(m)) / max(len(base_top5 | set(m)), 1) for m in seed_maps[1:]]
        consistency["lime_stability_top5_jaccard_mean"] = round(float(np.mean(jaccards)), 4)
        consistency["lime_top5_by_seed"] = seed_maps

    perm_path = config.REPORT_DIR / "permutation_importance.csv"
    if shap_imp is not None and perm_path.exists():
        perm_df = pd.read_csv(perm_path)
        s_map = shap_imp.set_index("feature")["mean_abs_shap"]
        common_raw = [f for f in perm_df["feature"] if f in s_map.index]
        if len(common_raw) >= 4:
            p_sub = perm_df.set_index("feature").loc[common_raw, "importance"]
            s_sub = s_map.loc[common_raw]
            rho, pval = stats.spearmanr(p_sub, s_sub)
            consistency["shap_vs_permutation_spearman"] = round(float(rho), 4)
            consistency["shap_vs_permutation_p"] = round(float(pval), 6)
            consistency["top5_shap"] = shap_imp["feature"].head(5).tolist()
            consistency["top5_permutation"] = perm_df["feature"].head(5).tolist()

    (config.REPORT_DIR / "xai_consistency_and_lime.json").write_text(json.dumps(consistency, indent=2))

    # Counterfactual sample for a non-buyer (borderline or FN)
    cf_idx = picks["fn"] if test.loc[picks["fn"], "proba"] < th else picks["tn"]
    cf = counterfactual_local(pipe, X.loc[[cf_idx]].reset_index(drop=True), th)
    (config.REPORT_DIR / "sample_counterfactual.json").write_text(json.dumps(cf, indent=2, default=str))
    logger.info("Phase 5 explainability artifacts saved")
