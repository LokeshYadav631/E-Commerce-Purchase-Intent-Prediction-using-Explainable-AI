"""Verify that every key metric in README.md, REPORT.md, and MODEL_CARD.md matches generated artifacts."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config


def main() -> None:
    meta = json.loads((config.MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    ci = pd.read_csv(config.REPORT_DIR / "test_metrics_ci.csv")
    early = pd.read_csv(config.REPORT_DIR / "early_session_comparison.csv")
    cal = pd.read_csv(config.REPORT_DIR / "calibration_comparison.csv")
    xai = json.loads((config.REPORT_DIR / "xai_consistency_and_lime.json").read_text(encoding="utf-8"))

    tm = meta["test_metrics"]["at_profit_threshold"]
    ci_full = ci[ci["model"] == "Full Model"].set_index("metric")
    e_row = early.iloc[1]
    cal_iso = cal[cal["method"] == meta.get("calibration_method", "isotonic")].iloc[0]

    expected_tokens = [
        meta["best_model"],
        f"{meta['threshold_profit']:.2f}",
        f"{tm['roc_auc']:.4f}",
        f"{tm['pr_auc']:.4f}",
        f"{tm['brier']:.4f}",
        f"{tm['recall']:.4f}",
        f"{ci_full.loc['roc_auc', 'ci_low_95']:.4f}",
        f"{ci_full.loc['pr_auc', 'ci_high_95']:.4f}",
        f"{e_row['roc_auc']:.4f}",
        f"{e_row['pr_auc']:.4f}",
    ]

    for doc_name in ("README.md", "REPORT.md", "MODEL_CARD.md"):
        text = (ROOT / doc_name).read_text(encoding="utf-8")
        missing = [tok for tok in expected_tokens if tok not in text]
        assert not missing, f"{doc_name} is missing expected metrics: {missing}"

    # Additional consistency checks for REPORT.md & README.md
    report_text = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    assert f"{cal_iso['oof_brier']:.4f}" in report_text, "REPORT.md missing OOF calibrated Brier"
    assert f"{xai['shap_vs_permutation_spearman']:.4f}" in report_text, "REPORT.md missing SHAP/Perm Spearman"

    # Ensure no hardcoded absolute user home paths leak into project docs or code
    home_str = str(Path.home())
    forbidden = [home_str, home_str.lower(), home_str.replace("\\", "/")]
    scan_files = (
        list(ROOT.glob("*.md"))
        + list((ROOT / "docs").glob("*.md"))
        + list((ROOT / "src").glob("*.py"))
        + list((ROOT / "api").glob("*.py"))
        + list((ROOT / "dashboard").rglob("*.py"))
        + list((ROOT / "tests").glob("*.py"))
        + list((ROOT / "scripts").glob("*.py"))
    )
    for path in scan_files:
        content = path.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in content, f"Absolute user path leaked in {path.name}: {bad}"

    print("check_numbers.py: ALL metrics and path-leak checks PASSED.")


if __name__ == "__main__":
    main()
