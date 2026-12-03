"""Build a clean submission archive of the project.

Usage (from the project folder):  python scripts/make_submission_zip.py
Creates  purchase-intent-xai-submission.zip  in the project folder, containing everything a reviewer needs
(code, data, trained models, reports, notebook, docs) and nothing they don't (virtual env, git history,
caches, MLflow local store, secrets, other zips).
"""

import logging
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_NAME = "purchase-intent-xai-submission.zip"
TOP_FOLDER = "purchase-intent-xai"

EXCLUDED_DIRS = {
    "venv",
    ".venv",
    "env",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".ipynb_checkpoints",
    "catboost_info",
    "mlruns",
    ".idea",
    ".vscode",
}
EXCLUDED_FILES = {"mlflow.db", ".env", ".DS_Store", "Thumbs.db", "cleanup_old_files.bat"}
EXCLUDED_SUFFIXES = {".zip", ".pyc", ".pyo", ".log"}

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("make_submission_zip")


def wanted(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    if any(part in EXCLUDED_DIRS for part in rel.parts[:-1]):
        return False
    return path.name not in EXCLUDED_FILES and path.suffix.lower() not in EXCLUDED_SUFFIXES


def main() -> int:
    required = [ROOT / "models" / "best_model.joblib", ROOT / "dataset" / "ecommerce_sessions.csv", ROOT / "README.md"]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        logger.error("Missing required files: %s (run `python run_pipeline.py` first)", ", ".join(missing))
        return 1
    out = ROOT / OUT_NAME
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and wanted(p))
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in files:
            zf.write(p, Path(TOP_FOLDER) / p.relative_to(ROOT))
    logger.info("Wrote %s  (%d files, %.1f MB)", out.name, len(files), out.stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
