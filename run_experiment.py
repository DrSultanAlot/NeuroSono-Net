"""
Main experiment runner — reproduces Table 2 (NeuroSono-Net row) and Table 3.

Usage:
    python scripts/run_experiment.py --config config/config.yaml
"""

import argparse
import json
import yaml
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.train import train
from src.utils import setup_logging


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--results_dir", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.results_dir:
        cfg["results_dir"] = args.results_dir

    setup_logging(cfg.get("log_level", "INFO"))
    metrics = train(cfg)

    print("\n" + "=" * 60)
    print("  NeuroSono-Net — Final Results (paper Table 2/3)")
    print("=" * 60)
    print(f"  Accuracy      : {metrics['accuracy']}%  (paper: 94.8%)")
    print(f"  Sensitivity   : {metrics['sensitivity']}%  (paper: 93.2%)")
    print(f"  Specificity   : {metrics['specificity']}%  (paper: 95.8%)")
    print(f"  F1-Score      : {metrics['f1_score']}%  (paper: 94.1%)")
    print(f"  AUC-ROC       : {metrics['auc_roc']}  (paper: 0.947)")
    if "ci" in metrics:
        ci = metrics["ci"]
        print(f"  Accuracy 95%CI: {ci['accuracy']}  (paper: 93.8–95.8%)")
    print("=" * 60)
    print("\nPer-class results (paper Table 3):")
    for pc in metrics.get("per_class", []):
        print(f"  {pc['class']:22s}  recall={pc['recall']}%  "
              f"spec={pc['specificity']}%  AUC={pc['auc_roc']}")


if __name__ == "__main__":
    main()
