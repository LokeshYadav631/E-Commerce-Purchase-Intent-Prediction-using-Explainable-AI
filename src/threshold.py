"""Business-value decision threshold (used by training AND the dashboard)."""

import numpy as np
import pandas as pd

from src import config


def profit_curve(
    y_true,
    proba,
    value=config.VALUE_PER_CONVERSION,
    cost=config.COST_PER_INTERVENTION,
    success=config.NUDGE_SUCCESS_RATE,
    grid=None,
) -> pd.DataFrame:
    """Expected profit when we intervene on every session scored >= threshold.

    profit = value * success * TP  -  cost * (TP + FP)
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    grid = np.linspace(0.02, 0.98, 97) if grid is None else grid
    rows = []
    for th in grid:
        pred = proba >= th
        tp = int(((pred) & (y_true == 1)).sum())
        fp = int(((pred) & (y_true == 0)).sum())
        fn = int(((~pred) & (y_true == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        rows.append(
            {
                "threshold": float(th),
                "targeted": tp + fp,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": prec,
                "recall": rec,
                "profit": value * success * tp - cost * (tp + fp),
            }
        )
    return pd.DataFrame(rows)


def best_threshold(y_true, proba, **kw) -> float:
    c = profit_curve(y_true, proba, **kw)
    return float(c.loc[c["profit"].idxmax(), "threshold"])
