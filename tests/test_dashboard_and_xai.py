import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dashboard.helpers import compute_psi, psi_table, validate_batch_df
from src import config
from src.explain import FIXED_FEATURES, counterfactual_local, lime_local, load_artifacts, occlusion_local
from src.predict import PurchaseIntentModel


def test_counterfactual_flips_non_buyer_without_touching_fixed_features():
    pipe, meta = load_artifacts()
    m = PurchaseIntentModel()
    s = dict(meta["baseline_session"])
    s["PageValues"] = 0.0
    row = pd.DataFrame([s])[config.RAW_FEATURE_COLS]
    cf = counterfactual_local(pipe, row, m.threshold)
    assert cf["achievable"] is True
    assert cf["new_probability"] >= m.threshold
    changed_feats = {c["feature"] for c in cf["changes"]}
    assert changed_feats.isdisjoint(set(FIXED_FEATURES))


def test_occlusion_and_lime_run_cleanly():
    pipe, meta = load_artifacts()
    bg = pd.read_csv(config.REPORT_DIR / "background_sample.csv").head(150)
    row = pd.DataFrame([meta["baseline_session"]])[config.RAW_FEATURE_COLS]
    occ = occlusion_local(pipe, row, meta["baseline_session"])
    assert len(occ) > 0
    lm = lime_local(pipe, row, bg, num_features=6)
    assert len(lm) == 6 and {"rule", "weight"}.issubset(lm.columns)


def test_dashboard_psi_calculation_and_validation():
    ref = pd.read_csv(config.REPORT_DIR / "background_sample.csv")
    assert compute_psi(ref["PageValues"].values, ref["PageValues"].values) < 0.01
    shifted = ref.copy()
    shifted["PageValues"] = shifted["PageValues"] + 50.0
    tbl = psi_table(ref, shifted)
    assert tbl.loc[tbl["feature"] == "PageValues", "psi"].iloc[0] > 0.25
    ok, missing = validate_batch_df(ref[config.RAW_FEATURE_COLS])
    assert ok and not missing
    ok2, missing2 = validate_batch_df(ref[["PageValues"]])
    assert not ok2 and len(missing2) > 0


def test_dashboard_main_page_renders_without_errors():
    """Smoke test: the Streamlit app loads the saved artifacts and renders the default page cleanly."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 6
