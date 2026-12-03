"""Phase 4 - Deep evaluation: bootstrap CIs, lift/gains, precision@k, threshold sensitivity,
early-session comparison, session-progress simulation, segment analysis, and error analysis."""

import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config
from src.threshold import best_threshold, profit_curve

logger = logging.getLogger(__name__)


def _bootstrap_ci(y_true, y_prob, th: float, n_boot: int = 1000, seed: int = config.RANDOM_STATE) -> list[dict]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)

    def _compute(yt, yp):
        pred = (yp >= th).astype(int)
        return {
            "accuracy": accuracy_score(yt, pred),
            "precision": precision_score(yt, pred, zero_division=0),
            "recall": recall_score(yt, pred, zero_division=0),
            "f1": f1_score(yt, pred, zero_division=0),
            "roc_auc": roc_auc_score(yt, yp),
            "pr_auc": average_precision_score(yt, yp),
            "brier": brier_score_loss(yt, yp),
        }

    point = _compute(y_true, y_prob)
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt_b = y_true[idx]
        if yt_b.min() == yt_b.max():
            continue
        vals = _compute(yt_b, y_prob[idx])
        for k, v in vals.items():
            boots[k].append(v)

    rows = []
    for k, val in point.items():
        arr = np.asarray(boots[k])
        rows.append(
            {
                "metric": k,
                "estimate": float(val),
                "ci_low_95": float(np.percentile(arr, 2.5)),
                "ci_high_95": float(np.percentile(arr, 97.5)),
            }
        )
    return rows


def _precision_at_k(y_true, proba_full, proba_early) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y_true), "full": np.asarray(proba_full), "early": np.asarray(proba_early)})
    base_rate = float(df["y"].mean())
    total_pos = max(int(df["y"].sum()), 1)
    rows = []
    for k_pct in (5, 10, 15, 20, 30, 50):
        k_n = max(1, int(round(len(df) * (k_pct / 100.0))))
        for model_label, col in [("Full Model", "full"), ("Early-Session Model", "early")]:
            top = df.sort_values(col, ascending=False).head(k_n)
            prec = float(top["y"].mean())
            rec = float(top["y"].sum() / total_pos)
            rows.append(
                {
                    "model": model_label,
                    "top_k_pct": k_pct,
                    "n_sessions": k_n,
                    "buyers_found": int(top["y"].sum()),
                    "precision_at_k": round(prec, 4),
                    "recall_captured": round(rec, 4),
                    "lift": round(prec / base_rate, 3) if base_rate > 0 else 0.0,
                }
            )
    res = pd.DataFrame(rows)
    res.to_csv(config.REPORT_DIR / "precision_at_k.csv", index=False)

    # Lift & cumulative gains plot
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    fracs = np.linspace(0.02, 1.0, 50)
    for model_label, col, color in [("Full Model", "full", "#16a34a"), ("Early-Session Model", "early", "#ea580c")]:
        ranked = df.sort_values(col, ascending=False)["y"].values
        gains = [ranked[: max(1, int(round(f * len(ranked))))].sum() / total_pos for f in fracs]
        lifts = [(g / f) for g, f in zip(gains, fracs)]
        ax[0].plot(fracs * 100, np.asarray(gains) * 100, label=model_label, color=color, lw=2)
        ax[1].plot(fracs * 100, lifts, label=model_label, color=color, lw=2)
    ax[0].plot([0, 100], [0, 100], "k--", lw=0.9, label="Random baseline")
    ax[0].set(title="Cumulative Gains Curve (test set)", xlabel="% of sessions targeted", ylabel="% of buyers captured")
    ax[0].legend(fontsize=8)
    ax[1].axhline(1.0, color="k", linestyle="--", linewidth=0.9, label="Random baseline (1.0x)")
    ax[1].set(title="Lift Curve (test set)", xlabel="% of sessions targeted", ylabel="Lift over random")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "eval_01_lift_gains.png", dpi=130)
    plt.close()
    return res


def _threshold_sensitivity(y_oof, p_oof, y_test, p_test) -> pd.DataFrame:
    rows = []
    for value in (20.0, 30.0, 40.0, 60.0, 80.0):
        for cost in (1.0, 2.0, 3.5, 5.0):
            for succ in (0.15, 0.25, 0.35, 0.50):
                th = best_threshold(y_oof, p_oof, value=value, cost=cost, success=succ)
                c_test = profit_curve(y_test, p_test, value=value, cost=cost, success=succ, grid=np.array([th]))
                row = c_test.iloc[0]
                rows.append(
                    {
                        "margin": value,
                        "cost": cost,
                        "success_rate": succ,
                        "optimal_threshold_oof": round(th, 2),
                        "test_profit": round(float(row["profit"]), 2),
                        "test_targeted": int(row["targeted"]),
                        "test_precision": round(float(row["precision"]), 4),
                        "test_recall": round(float(row["recall"]), 4),
                    }
                )
    sens_df = pd.DataFrame(rows)
    sens_df.to_csv(config.REPORT_DIR / "threshold_sensitivity.csv", index=False)

    sub = sens_df[sens_df["success_rate"] == config.NUDGE_SUCCESS_RATE]
    piv_th = sub.pivot(index="margin", columns="cost", values="optimal_threshold_oof")
    piv_pr = sub.pivot(index="margin", columns="cost", values="test_profit")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.heatmap(piv_th, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax[0])
    ax[0].set_title(f"Optimal OOF Threshold (success_rate={config.NUDGE_SUCCESS_RATE})")
    sns.heatmap(piv_pr, annot=True, fmt=".0f", cmap="YlGn", ax=ax[1])
    ax[1].set_title(f"Realized Test Profit (success_rate={config.NUDGE_SUCCESS_RATE})")
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "eval_02_threshold_sensitivity.png", dpi=130)
    plt.close()
    return sens_df


def _session_progress_sim(full_pipe, early_pipe, scored_df: pd.DataFrame) -> pd.DataFrame:
    """Simulate 25%, 50%, 75%, 100% session progress on held-out test set."""
    y_true = scored_df[config.TARGET].values
    X_raw = scored_df[config.RAW_FEATURE_COLS].copy()
    count_cols = ["Administrative", "Informational", "ProductRelated"]
    dur_cols = ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration"]

    rows = []
    for pct in (0.25, 0.50, 0.75, 1.00):
        X_sim = X_raw.copy()
        for c in count_cols:
            X_sim[c] = np.round(X_sim[c] * pct).astype(int)
        for c in dur_cols:
            X_sim[c] = X_sim[c] * pct
        # Early in session (25%/50%): visitor has not yet reached checkout/revenue pages -> PageValues = 0
        if pct <= 0.50:
            X_sim["PageValues"] = 0.0

        p_full = full_pipe.predict_proba(X_sim)[:, 1]
        p_early = early_pipe.predict_proba(X_sim)[:, 1]
        for label, p in [("Full Model (with PageValues)", p_full), ("Early-Session Model (no PageValues)", p_early)]:
            rows.append(
                {
                    "progress_pct": int(pct * 100),
                    "pagevalues_available": pct > 0.50,
                    "model": label,
                    "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
                    "pr_auc": round(float(average_precision_score(y_true, p)), 4),
                    "brier": round(float(brier_score_loss(y_true, p)), 4),
                }
            )

    sim_df = pd.DataFrame(rows)
    sim_df.to_csv(config.REPORT_DIR / "session_progress_sim.csv", index=False)

    plt.figure(figsize=(7.5, 4.2))
    for label, color in [("Full Model (with PageValues)", "#2563eb"), ("Early-Session Model (no PageValues)", "#16a34a")]:
        sub = sim_df[sim_df["model"] == label]
        plt.plot(sub["progress_pct"], sub["pr_auc"], marker="o", lw=2, label=label, color=color)
    plt.axvline(62.5, color="grey", linestyle="--", lw=1, label="PageValues becomes observed (>50%)")
    plt.title("Session-Progress Simulation (Test PR-AUC at 25%-100% of visit)")
    plt.xlabel("Observed session progress (%)")
    plt.ylabel("PR-AUC")
    plt.ylim(0, 1.0)
    plt.xticks([25, 50, 75, 100])
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "eval_03_session_progress.png", dpi=130)
    plt.close()
    return sim_df


def _segment_analysis(scored_df: pd.DataFrame, th: float) -> pd.DataFrame:
    overall_pr = float(average_precision_score(scored_df[config.TARGET], scored_df["proba"]))
    overall_rec = float(recall_score(scored_df[config.TARGET], (scored_df["proba"] >= th).astype(int)))
    rows = []
    for col in ("VisitorType", "Month", "TrafficType", "Region"):
        for val, grp in scored_df.groupby(col):
            n = int(len(grp))
            pos = int(grp[config.TARGET].sum())
            if n < 30 or pos < 3 or pos == n:
                continue
            yt = grp[config.TARGET].values
            yp = grp["proba"].values
            pred = (yp >= th).astype(int)
            pr_auc = float(average_precision_score(yt, yp))
            rec = float(recall_score(yt, pred, zero_division=0))
            rows.append(
                {
                    "segment_col": col,
                    "segment_val": str(val),
                    "n_sessions": n,
                    "positives": pos,
                    "conversion_rate": round(pos / n, 4),
                    "pr_auc": round(pr_auc, 4),
                    "roc_auc": round(float(roc_auc_score(yt, yp)), 4),
                    "precision": round(float(precision_score(yt, pred, zero_division=0)), 4),
                    "recall": round(rec, 4),
                    "f1": round(float(f1_score(yt, pred, zero_division=0)), 4),
                    "brier": round(float(brier_score_loss(yt, yp)), 4),
                    "flagged_low_perf": bool(pr_auc < overall_pr - 0.08 or rec < overall_rec - 0.10),
                }
            )
    seg_df = pd.DataFrame(rows).sort_values(["segment_col", "pr_auc"], ascending=[True, True]).reset_index(drop=True)
    seg_df.to_csv(config.REPORT_DIR / "segment_performance.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, col in enumerate(("VisitorType", "Month")):
        sub = seg_df[seg_df["segment_col"] == col].sort_values("pr_auc")
        colors = ["#dc2626" if f else "#2563eb" for f in sub["flagged_low_perf"]]
        ax[i].barh(sub["segment_val"], sub["pr_auc"], color=colors)
        ax[i].axvline(overall_pr, color="k", linestyle="--", lw=1, label=f"Overall ({overall_pr:.3f})")
        ax[i].set_title(f"Test PR-AUC by {col} (n>=30)")
        ax[i].set_xlabel("PR-AUC")
        ax[i].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "eval_04_segments.png", dpi=130)
    plt.close()
    return seg_df


def _error_analysis(scored_df: pd.DataFrame, th: float) -> dict:
    fp = scored_df[(scored_df[config.TARGET] == 0) & (scored_df["proba"] >= th)].sort_values("proba", ascending=False)
    fn = scored_df[(scored_df[config.TARGET] == 1) & (scored_df["proba"] < th)].sort_values("proba", ascending=True)
    tn = scored_df[(scored_df[config.TARGET] == 0) & (scored_df["proba"] < th)]
    tp = scored_df[(scored_df[config.TARGET] == 1) & (scored_df["proba"] >= th)]

    summary_cols = ["ProductRelated", "ProductRelated_Duration", "PageValues", "ExitRates", "BounceRates", "proba"]
    out = {
        "threshold_used": float(th),
        "counts": {"TP": int(len(tp)), "FP": int(len(fp)), "TN": int(len(tn)), "FN": int(len(fn))},
        "fp_mean_profile": fp[summary_cols].mean().round(3).to_dict() if len(fp) else {},
        "tn_mean_profile": tn[summary_cols].mean().round(3).to_dict() if len(tn) else {},
        "fn_mean_profile": fn[summary_cols].mean().round(3).to_dict() if len(fn) else {},
        "tp_mean_profile": tp[summary_cols].mean().round(3).to_dict() if len(tp) else {},
        "top_10_confident_false_positives": fp.head(10)[config.RAW_FEATURE_COLS[:10] + ["Month", "VisitorType", "proba"]]
        .round(4)
        .to_dict("records"),
        "top_10_confident_false_negatives": fn.head(10)[config.RAW_FEATURE_COLS[:10] + ["Month", "VisitorType", "proba"]]
        .round(4)
        .to_dict("records"),
    }
    (config.REPORT_DIR / "error_analysis.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def run_evaluation() -> dict:
    """Execute Phase 4 evaluation suite on saved artifacts and test predictions."""
    sns.set_theme(style="whitegrid")
    meta = json.loads((config.MODEL_DIR / "metadata.json").read_text())
    full_pipe = joblib.load(config.MODEL_DIR / "best_model.joblib")
    early_pipe = joblib.load(config.MODEL_DIR / "early_session_model.joblib")
    scored = pd.read_csv(config.REPORT_DIR / "test_sessions_scored.csv")
    oof = pd.read_csv(config.REPORT_DIR / "oof_predictions.csv")

    th_full = float(meta["threshold_profit"])
    th_early = float(meta["early_session_threshold_profit"])
    y_test = scored[config.TARGET].values
    p_full = scored["proba"].values
    p_early = scored["early_proba"].values

    # 1. Bootstrap CIs
    ci_full = _bootstrap_ci(y_test, p_full, th_full)
    ci_early = _bootstrap_ci(y_test, p_early, th_early)
    ci_rows = [dict(model="Full Model", **r) for r in ci_full] + [dict(model="Early-Session Model", **r) for r in ci_early]
    ci_df = pd.DataFrame(ci_rows).round(4)
    ci_df.to_csv(config.REPORT_DIR / "test_metrics_ci.csv", index=False)

    # 2. Precision@K + Lift & Cumulative Gains
    pk_df = _precision_at_k(y_test, p_full, p_early)

    # 3. Threshold sensitivity heatmap
    sens_df = _threshold_sensitivity(oof["y_true"].values, oof["proba"].values, y_test, p_full)

    # 4. Early-session vs full model comparison table
    early_comp = []
    for label, p, th in [
        ("Full Model (with PageValues)", p_full, th_full),
        ("Early-Session Model (no PageValues)", p_early, th_early),
    ]:
        pred = (p >= th).astype(int)
        c_row = profit_curve(y_test, p, grid=np.array([th])).iloc[0]
        early_comp.append(
            {
                "model": label,
                "threshold_profit": round(th, 2),
                "roc_auc": round(float(roc_auc_score(y_test, p)), 4),
                "pr_auc": round(float(average_precision_score(y_test, p)), 4),
                "brier": round(float(brier_score_loss(y_test, p)), 4),
                "log_loss": round(float(log_loss(y_test, np.clip(p, 1e-7, 1 - 1e-7))), 4),
                "precision_at_th": round(float(precision_score(y_test, pred, zero_division=0)), 4),
                "recall_at_th": round(float(recall_score(y_test, pred)), 4),
                "f1_at_th": round(float(f1_score(y_test, pred)), 4),
                "test_profit": round(float(c_row["profit"]), 2),
            }
        )
    pd.DataFrame(early_comp).to_csv(config.REPORT_DIR / "early_session_comparison.csv", index=False)

    # 5. Session-progress simulation
    sim_df = _session_progress_sim(full_pipe, early_pipe, scored)

    # 6. Segment analysis
    seg_df = _segment_analysis(scored, th_full)

    # 7. Error analysis
    err = _error_analysis(scored, th_full)

    logger.info("Phase 4 evaluation complete: CI, lift/gains, sensitivity, early-session, progress sim, segments, errors saved")
    return {
        "n_ci_rows": len(ci_df),
        "n_segments": len(seg_df),
        "error_counts": err["counts"],
        "n_sensitivity": len(sens_df),
        "n_pk": len(pk_df),
        "n_sim": len(sim_df),
    }
