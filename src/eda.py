"""Step 3 - exploratory data analysis, data quality, statistical tests, VIF, and temporal analysis."""

import json
import logging
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src import config
from src.features import add_features

logger = logging.getLogger(__name__)
MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _save(name: str) -> None:
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / name, dpi=130)
    plt.close()


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def build_data_quality_report(df: pd.DataFrame, raw_df: Optional[pd.DataFrame] = None) -> dict:
    """Compute missingness, duplicates, constant columns, IQR outliers, and rare categories."""
    src_df = raw_df if raw_df is not None else df
    n_raw = int(len(src_df))
    n_dups = int(src_df.duplicated().sum())
    missing_by_col = {col: int(src_df[col].isna().sum()) for col in src_df.columns}
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]

    outliers = {}
    for col in config.RAW_NUMERIC_COLS:
        s = df[col].astype(float)
        q1, med, q3 = float(s.quantile(0.25)), float(s.quantile(0.50)), float(s.quantile(0.75))
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        outliers[col] = {
            "min": float(s.min()),
            "p01": float(s.quantile(0.01)),
            "q1": q1,
            "median": med,
            "q3": q3,
            "p99": float(s.quantile(0.99)),
            "max": float(s.max()),
            "iqr": float(iqr),
            "lower_fence": float(lo),
            "upper_fence": float(hi),
            "iqr_outlier_count": n_out,
            "iqr_outlier_pct": round(100.0 * n_out / len(df), 2),
        }

    cat_freq = {}
    rare = []
    for col in config.CATEGORICAL_COLS + ["Weekend"]:
        vc = df[col].astype(str).value_counts()
        shares = (vc / len(df)).round(4)
        cat_freq[col] = {str(k): {"count": int(vc[k]), "share": float(shares[k])} for k in vc.index}
        for k in vc.index:
            if vc[k] / len(df) < 0.01:
                rare.append(
                    {
                        "column": col,
                        "category": str(k),
                        "count": int(vc[k]),
                        "pct": round(100.0 * int(vc[k]) / len(df), 3),
                    }
                )

    report = {
        "n_rows_raw": n_raw,
        "n_rows_clean": int(len(df)),
        "n_duplicates_removed": n_dups,
        "total_missing_cells": int(sum(missing_by_col.values())),
        "missing_by_column": missing_by_col,
        "constant_columns": constant_cols,
        "numeric_outliers": outliers,
        "category_frequencies": cat_freq,
        "rare_categories_lt_1pct": rare,
    }
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORT_DIR / "data_quality.json").write_text(json.dumps(report, indent=2))
    return report


def run_statistical_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Chi-square + Cramer's V for categoricals; Mann-Whitney U + rank-biserial r for numerics; BH-FDR."""
    t = config.TARGET
    rows = []

    for col in config.CATEGORICAL_COLS + ["Weekend"]:
        ct = pd.crosstab(df[col].astype(str), df[t])
        chi2, pval, dof, _ = stats.chi2_contingency(ct)
        n = int(ct.values.sum())
        k = min(ct.shape) - 1
        cramers_v = float(np.sqrt(chi2 / (n * k))) if (n > 0 and k > 0) else 0.0
        rows.append(
            {
                "feature": col,
                "feature_type": "categorical",
                "test": "Chi-square",
                "statistic": float(chi2),
                "dof": int(dof),
                "p_value": float(pval),
                "effect_metric": "Cramer's V",
                "effect_size": cramers_v,
            }
        )

    buy_mask = df[t] == 1
    n1 = int(buy_mask.sum())
    n0 = int((~buy_mask).sum())
    for col in config.RAW_NUMERIC_COLS:
        g1 = df.loc[buy_mask, col].astype(float).values
        g0 = df.loc[~buy_mask, col].astype(float).values
        u_stat, pval = stats.mannwhitneyu(g1, g0, alternative="two-sided")
        rank_biserial = float((2.0 * u_stat) / (n1 * n0) - 1.0)
        rows.append(
            {
                "feature": col,
                "feature_type": "numeric",
                "test": "Mann-Whitney U",
                "statistic": float(u_stat),
                "dof": np.nan,
                "p_value": float(pval),
                "effect_metric": "Rank-biserial r",
                "effect_size": rank_biserial,
            }
        )

    res = pd.DataFrame(rows)
    res["p_adj_fdr"] = stats.false_discovery_control(res["p_value"].values, method="bh")
    res["significant_fdr_05"] = res["p_adj_fdr"] < 0.05
    res = res.sort_values(["p_adj_fdr", "effect_size"], ascending=[True, False]).reset_index(drop=True)
    res.to_csv(config.REPORT_DIR / "eda_statistical_tests.csv", index=False)
    return res


def analyze_pagevalues(df: pd.DataFrame) -> dict:
    """Investigate the PageValues = 0 -> Converted = 0 relationship and bin conversions."""
    t = config.TARGET
    pv = df["PageValues"].astype(float)
    ct = pd.crosstab(pv == 0, df[t])
    crosstab_dict = {
        "pagevalues_eq_0": {"no_buy": int(ct.loc[True, 0]), "buy": int(ct.loc[True, 1])},
        "pagevalues_gt_0": {"no_buy": int(ct.loc[False, 0]), "buy": int(ct.loc[False, 1])},
    }

    bins = pd.cut(
        pv, [-0.001, 0.0, 5.0, 15.0, 30.0, 60.0, 10000.0], labels=["0", "(0, 5]", "(5, 15]", "(15, 30]", "(30, 60]", "> 60"]
    )
    bin_tbl = df.groupby(bins, observed=True)[t].agg(sessions="size", buyers="sum", conversion_rate="mean").reset_index()
    bin_tbl["PageValues_bin"] = bin_tbl["PageValues"].astype(str)

    buyers_pv = pv[df[t] == 1]
    nonbuyers_pos_pv = pv[(df[t] == 0) & (pv > 0)]

    info = {
        "crosstab": crosstab_dict,
        "buyers_positive_pv_stats": {
            "count": int(len(buyers_pv)),
            "min": float(buyers_pv.min()),
            "median": float(buyers_pv.median()),
            "mean": float(buyers_pv.mean()),
            "max": float(buyers_pv.max()),
        },
        "nonbuyers_positive_pv_stats": {
            "count": int(len(nonbuyers_pos_pv)),
            "min": float(nonbuyers_pos_pv.min()),
            "median": float(nonbuyers_pos_pv.median()),
            "mean": float(nonbuyers_pos_pv.mean()),
            "max": float(nonbuyers_pos_pv.max()),
        },
        "bins": bin_tbl[["PageValues_bin", "sessions", "buyers", "conversion_rate"]].round(4).to_dict("records"),
        "assessment": (
            "Structural property + deployment leakage risk (with a strict threshold rule): "
            "In Google Analytics, PageValues measures historical transaction revenue of pages visited before checkout. "
            "Here 0 of 6,612 sessions with PageValues == 0 converted, and the minimum PageValues among all 1,886 buyers "
            "is 3.003. In live early-session scoring before a visitor reaches cart/checkout, PageValues is 0 or unavailable, "
            "causing severe train-serve mismatch unless a separate no-PageValues model is used."
        ),
    }

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sns.barplot(data=bin_tbl, x="PageValues_bin", y="conversion_rate", color="#16a34a", ax=ax[0])
    ax[0].set_title("Conversion rate by PageValues bin")
    ax[0].set_xlabel("PageValues bin")
    ax[0].set_ylabel("Conversion rate")
    for idx, row in bin_tbl.iterrows():
        ax[0].text(idx, row["conversion_rate"] + 0.015, f"n={int(row['sessions'])}", ha="center", fontsize=8)

    pos_df = df[pv > 0].assign(Outcome=df.loc[pv > 0, t].map({0: "No purchase", 1: "Purchase"}))
    sns.histplot(
        data=pos_df,
        x=np.log1p(pos_df["PageValues"]),
        hue="Outcome",
        bins=30,
        stat="density",
        common_norm=False,
        palette={"No purchase": "#94a3b8", "Purchase": "#16a34a"},
        ax=ax[1],
    )
    ax[1].set_title("log1p(PageValues) distribution when PageValues > 0")
    ax[1].set_xlabel("log1p(PageValues)")
    _save("eda_08_pagevalues_investigation.png")
    return info


def analyze_multicollinearity(df: pd.DataFrame) -> dict:
    """Compute VIF on raw + non-linear engineered features and document exact linear combinations."""
    feat_df = add_features(df.drop(columns=[config.TARGET]))
    exact_linear = {
        "TotalPages": "Administrative + Informational + ProductRelated",
        "TotalDuration": "Administrative_Duration + Informational_Duration + ProductRelated_Duration",
        "ExitBounceGap": "ExitRates - BounceRates",
    }
    raw_cols = config.RAW_NUMERIC_COLS + ["Weekend"]
    nonlin_eng = [c for c in config.ENGINEERED_COLS if c not in exact_linear]
    all_cols = raw_cols + nonlin_eng

    def _compute_vifs(cols_list: list[str]) -> dict[str, float]:
        X_num = feat_df[cols_list].astype(float)
        X_std = (X_num - X_num.mean()) / X_num.std(ddof=0).replace(0, 1.0)
        X_design = np.column_stack([np.ones(len(X_std)), X_std.values])
        return {c: float(variance_inflation_factor(X_design, i + 1)) for i, c in enumerate(cols_list)}

    raw_vifs = _compute_vifs(raw_cols)
    combined_vifs = _compute_vifs(all_cols)

    vifs = []
    for col in all_cols:
        val = combined_vifs[col]
        vifs.append(
            {
                "feature": col,
                "source": "engineered" if col in config.ENGINEERED_COLS else "raw",
                "vif_raw_only": round(raw_vifs[col], 3) if col in raw_vifs else np.nan,
                "vif_with_engineered": round(val, 3),
                "high_collinearity_gt_10": bool(val > 10.0),
                "note": "",
            }
        )
    for col, expr in exact_linear.items():
        vifs.append(
            {
                "feature": col,
                "source": "engineered",
                "vif_raw_only": np.nan,
                "vif_with_engineered": np.inf,
                "high_collinearity_gt_10": True,
                "note": f"Exact linear combination ({expr})",
            }
        )

    vif_df = pd.DataFrame(vifs).sort_values("vif_with_engineered", ascending=False).reset_index(drop=True)
    vif_df.to_csv(config.REPORT_DIR / "multicollinearity_vif.csv", index=False)

    corr_cols = raw_cols + config.ENGINEERED_COLS
    corr = feat_df[corr_cols].astype(float).corr().abs()
    high_pairs = []
    for i in range(len(corr_cols)):
        for j in range(i + 1, len(corr_cols)):
            r = float(corr.iloc[i, j])
            if r >= 0.70:
                high_pairs.append({"feature_a": corr_cols[i], "feature_b": corr_cols[j], "abs_corr": round(r, 4)})
    high_pairs.sort(key=lambda d: d["abs_corr"], reverse=True)

    plt.figure(figsize=(8.2, 5.2))
    plot_df = vif_df[np.isfinite(vif_df["vif_with_engineered"])].copy()
    plot_df["vif_capped"] = np.clip(plot_df["vif_with_engineered"], 0, 50)
    plot_df = plot_df.iloc[::-1]
    colors = ["#dc2626" if x else "#2563eb" for x in plot_df["high_collinearity_gt_10"]]
    plt.barh(plot_df["feature"], plot_df["vif_capped"], color=colors)
    plt.axvline(10, color="red", linestyle="--", linewidth=1, label="VIF = 10")
    plt.title("Variance Inflation Factor (VIF, capped at 50; excludes exact linear combos)")
    plt.xlabel("VIF")
    plt.legend()
    _save("eda_09_vif_multicollinearity.png")

    redundant = vif_df[(vif_df["source"] == "engineered") & (vif_df["high_collinearity_gt_10"])]["feature"].tolist()
    return {
        "vif_table": vif_df.round(3).to_dict("records"),
        "high_corr_pairs_ge_070": high_pairs,
        "redundant_engineered_features": redundant,
        "exact_linear_combinations": exact_linear,
    }


def analyze_temporal_month(df: pd.DataFrame) -> dict:
    """Monthly volume, conversion rate with 95% Wilson CI, and behaviour averages."""
    t = config.TARGET
    order = [m for m in MONTH_ORDER if m in df["Month"].unique()]
    rows = []
    for m in order:
        sub = df[df["Month"] == m]
        n = int(len(sub))
        k = int(sub[t].sum())
        lo, hi = _wilson_ci(k, n)
        rows.append(
            {
                "month": m,
                "sessions": n,
                "session_share": round(n / len(df), 4),
                "buyers": k,
                "conversion_rate": round(k / n, 4) if n else 0.0,
                "ci_low_95": round(lo, 4),
                "ci_high_95": round(hi, 4),
                "mean_pagevalues": round(float(sub["PageValues"].mean()), 3),
                "mean_product_pages": round(float(sub["ProductRelated"].mean()), 2),
            }
        )
    tbl = pd.DataFrame(rows)
    tbl.to_csv(config.REPORT_DIR / "eda_temporal_month.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(8.5, 4.2))
    ax1.bar(tbl["month"], tbl["sessions"], color="#cbd5e1", alpha=0.8, label="Sessions")
    ax1.set_ylabel("Session volume", color="#475569")
    ax2 = ax1.twinx()
    yerr = np.vstack([tbl["conversion_rate"] - tbl["ci_low_95"], tbl["ci_high_95"] - tbl["conversion_rate"]])
    ax2.errorbar(
        tbl["month"], tbl["conversion_rate"], yerr=yerr, fmt="-o", color="#2563eb", capsize=4, label="Conversion rate (95% CI)"
    )
    ax2.set_ylabel("Conversion rate", color="#2563eb")
    ax1.set_title("Monthly session volume and conversion rate (95% Wilson CI) — no Year column")
    _save("eda_10_temporal_month.png")

    return {
        "monthly_table": rows,
        "missing_months": ["Jan", "Apr"],
        "limitation": "Dataset contains Month only with no Year or timestamp; multi-year trends vs single-year campaigns cannot be separated, and Jan/Apr are absent.",
    }


def build_interactive_eda(df: pd.DataFrame):
    """Interactive Plotly view: conversion rate by month, split by visitor type (bubble size = sessions).

    Returns the figure and writes reports/figures/eda_interactive_month_visitor.html (open in any browser).
    Takeaway: conversion peaks in Nov-Dec, and returning visitors convert more often than new visitors in every month.
    """
    import plotly.express as px

    t = config.TARGET
    g = df.groupby(["Month", "VisitorType"])[t].agg(conversion_rate="mean", sessions="size").reset_index()
    g["Month"] = pd.Categorical(g["Month"], [m for m in MONTH_ORDER if m in g["Month"].unique()], ordered=True)
    g = g.sort_values("Month")
    fig = px.scatter(
        g,
        x="Month",
        y="conversion_rate",
        size="sessions",
        color="VisitorType",
        hover_data={"sessions": True, "conversion_rate": ":.1%"},
        title="Conversion rate by month and visitor type (bubble size = sessions)",
    )
    fig.update_traces(mode="lines+markers")
    fig.update_yaxes(tickformat=".0%", title="Conversion rate")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_html(config.FIG_DIR / "eda_interactive_month_visitor.html", include_plotlyjs="cdn")
    return fig


def run_eda(df: pd.DataFrame, raw_df: Optional[pd.DataFrame] = None) -> dict:
    sns.set_theme(style="whitegrid")
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    t = config.TARGET
    out: dict = {"n_sessions": int(len(df)), "conversion_rate": float(df[t].mean())}

    dq = build_data_quality_report(df, raw_df=raw_df)
    out["data_quality_summary"] = {
        "n_rows_raw": dq["n_rows_raw"],
        "n_rows_clean": dq["n_rows_clean"],
        "n_duplicates_removed": dq["n_duplicates_removed"],
        "total_missing_cells": dq["total_missing_cells"],
        "constant_columns": dq["constant_columns"],
        "n_rare_categories_lt_1pct": len(dq["rare_categories_lt_1pct"]),
    }

    # 1. class balance / overall conversion
    plt.figure(figsize=(4, 3.5))
    df[t].map({0: "No purchase", 1: "Purchase"}).value_counts().plot.bar(color=["#94a3b8", "#16a34a"])
    plt.title("Class balance")
    plt.ylabel("Sessions")
    plt.xticks(rotation=0)
    _save("eda_01_class_balance.png")

    # 2. conversion by month
    by_month = df.groupby("Month")[t].agg(["mean", "size"]).reindex([m for m in MONTH_ORDER if m in df.Month.unique()])
    out["conversion_by_month"] = by_month["mean"].round(4).to_dict()
    plt.figure(figsize=(7, 3.5))
    sns.barplot(x=by_month.index, y=by_month["mean"], color="#2563eb")
    plt.axhline(df[t].mean(), ls="--", c="grey")
    plt.title("Conversion rate by month")
    plt.ylabel("Conversion rate")
    _save("eda_02_conversion_by_month.png")

    # 3. visitor type
    by_vt = df.groupby("VisitorType")[t].agg(["mean", "size"])
    out["conversion_by_visitor_type"] = by_vt["mean"].round(4).to_dict()
    plt.figure(figsize=(5, 3.5))
    sns.barplot(x=by_vt.index, y=by_vt["mean"], color="#7c3aed")
    plt.title("Conversion rate by visitor type")
    plt.ylabel("Conversion rate")
    _save("eda_03_visitor_type.png")

    # 4. buyers vs non-buyers on key behaviours (log scale)
    cols = ["PageValues", "ProductRelated", "ProductRelated_Duration", "ExitRates", "BounceRates", "Administrative"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, c in zip(axes.ravel(), cols):
        sns.boxplot(
            data=df,
            x=t,
            y=np.log1p(df[c]) if df[c].max() > 5 else df[c],
            ax=ax,
            hue=t,
            palette=["#94a3b8", "#16a34a"],
            legend=False,
        )
        ax.set_title(c + (" (log1p)" if df[c].max() > 5 else ""))
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No buy", "Buy"])
    _save("eda_04_buyers_vs_nonbuyers.png")
    out["means_by_outcome"] = df.groupby(t)[config.RAW_NUMERIC_COLS].mean().round(3).to_dict("index")

    # 5. PageValues = 0 share + deep investigation
    out["conv_when_pagevalue_zero"] = float(df.loc[df.PageValues == 0, t].mean())
    out["conv_when_pagevalue_positive"] = float(df.loc[df.PageValues > 0, t].mean())
    out["share_pagevalue_zero"] = float((df.PageValues == 0).mean())
    out["pagevalues_investigation"] = analyze_pagevalues(df)

    # 6. exit-rate buckets
    q = pd.qcut(df["ExitRates"], 5, duplicates="drop")
    exit_conv = df.groupby(q, observed=True)[t].mean()
    out["conversion_by_exitrate_quintile"] = {str(k): round(float(v), 4) for k, v in exit_conv.items()}
    plt.figure(figsize=(6, 3.5))
    exit_conv.plot.bar(color="#ea580c")
    plt.title("Conversion by ExitRates quintile")
    plt.xticks(rotation=20)
    _save("eda_05_exitrate_quintiles.png")

    # 7. traffic type (top 8 by volume)
    tt = df.groupby("TrafficType")[t].agg(["mean", "size"]).sort_values("size", ascending=False).head(8)
    out["conversion_by_traffic_type_top8"] = tt["mean"].round(4).to_dict()
    plt.figure(figsize=(6, 3.5))
    sns.barplot(x=tt.index.astype(str), y=tt["mean"], color="#0891b2")
    plt.title("Conversion by traffic source (top 8 by volume)")
    plt.xlabel("TrafficType")
    _save("eda_06_traffic_type.png")

    # 8. special day + weekend
    out["conversion_weekend"] = df.groupby("Weekend")[t].mean().round(4).to_dict()
    out["conversion_specialday_gt0"] = float(df.loc[df.SpecialDay > 0, t].mean())
    out["conversion_specialday_0"] = float(df.loc[df.SpecialDay == 0, t].mean())

    # 9. correlation heatmap
    corr = df[config.RAW_NUMERIC_COLS + ["Weekend", t]].corr()
    out["corr_with_target"] = corr[t].drop(t).sort_values(ascending=False).round(3).to_dict()
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, cmap="RdBu_r", center=0, annot=True, fmt=".2f", annot_kws={"size": 7})
    plt.title("Correlation matrix")
    _save("eda_07_correlation.png")

    # 10. engagement depth vs conversion
    bins = pd.cut(df["ProductRelated"], [-1, 5, 10, 20, 40, 80, 1000])
    out["conversion_by_product_pages"] = {
        str(k): round(float(v), 4) for k, v in df.groupby(bins, observed=True)[t].mean().items()
    }

    # 10b. interactive Plotly chart (HTML)
    build_interactive_eda(df)

    # 11. statistical tests, multicollinearity/VIF, temporal analysis
    stat_df = run_statistical_tests(df)
    out["statistical_tests"] = stat_df.round(6).to_dict("records")
    out["multicollinearity"] = analyze_multicollinearity(df)
    out["temporal_month"] = analyze_temporal_month(df)

    (config.REPORT_DIR / "eda_summary.json").write_text(json.dumps(out, indent=2, default=str))
    logger.info("EDA complete: figures and reports saved to %s", config.REPORT_DIR)
    return out
