"""Run the whole project end to end:  python run_pipeline.py"""

import json
import logging

from src import config
from src.data import clean_data, load_data
from src.eda import run_eda
from src.evaluate import run_evaluation
from src.explain import generate_global_explanations
from src.train import run_training

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("matplotlib").setLevel(logging.WARNING)

if __name__ == "__main__":
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_data()
    df = clean_data(raw_df)
    run_eda(df, raw_df=raw_df)
    meta = run_training(df)
    run_evaluation()
    generate_global_explanations()
    print(json.dumps({k: meta[k] for k in ("best_model", "threshold_profit", "test_metrics", "pagevalues_ablation")}, indent=2))
