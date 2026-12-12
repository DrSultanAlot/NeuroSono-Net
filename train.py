"""
Training Entry Point for NeuroSono-Net
========================================
Orchestrates: data loading → model construction → federated training
→ evaluation → checkpoint saving.

Fixed random seed: 42 (for full reproducibility).
"""

import os
import json
import logging
import argparse
from datetime import datetime
from pathlib import Path

import torch
import numpy as np
import random

from .model import build_neurosononet
from .data_loader import (UltrasoundDataset, PartitionBuilder,
                           get_partition_loaders)
from .preprocessing import get_train_transforms, get_val_transforms
from .federated import FederatedTrainer
from .evaluate import Evaluator
from .utils import set_seed, setup_logging, save_checkpoint

logger = logging.getLogger(__name__)


def train(config: dict) -> dict:
    """Full training pipeline.

    Args:
        config: Parsed config dict (from config/config.yaml).

    Returns:
        Final evaluation metrics dict.
    """
    # -----------------------------------------------------------------------
    # Reproducibility
    # -----------------------------------------------------------------------
    seed = config.get("seed", 42)
    set_seed(seed)
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s  |  Seed: %d", device, seed)

    # -----------------------------------------------------------------------
    # Data
    # -----------------------------------------------------------------------
    data_root = config["data"]["root"]
    annotation_file = config["data"]["annotation_file"]

    train_tf = get_train_transforms(
        image_size=config["data"].get("image_size", 224),
        clip_limit=config["data"].get("clahe_clip_limit", 2.0),
    )
    val_tf = get_val_transforms(
        image_size=config["data"].get("image_size", 224),
        clip_limit=config["data"].get("clahe_clip_limit", 2.0),
    )

    full_dataset = UltrasoundDataset(
        annotation_file=annotation_file,
        data_root=data_root,
        transform=train_tf,
    )

    builder = PartitionBuilder(full_dataset, seed=seed)
    partitions = builder.build()

    train_loaders, val_loaders, partition_sizes = get_partition_loaders(
        partitions,
        batch_size=config["training"]["batch_size"],
        num_workers=config["training"].get("num_workers", 4),
        val_split=config["data"].get("val_split", 0.1),
        seed=seed,
    )

    # -----------------------------------------------------------------------
    # Model
    # -----------------------------------------------------------------------
    model = build_neurosononet(config["model"])
    logger.info("Model parameters: %s", f"{model.get_num_parameters():,}")

    # -----------------------------------------------------------------------
    # Federated trainer
    # -----------------------------------------------------------------------
    trainer = FederatedTrainer(
        global_model=model,
        partition_loaders=train_loaders,
        partition_sizes=partition_sizes,
        n_rounds=config["training"]["n_rounds"],
        local_epochs=config["training"]["local_epochs"],
        lr=config["training"]["lr"],
        clip_norm=config["privacy"]["clip_norm"],
        noise_multiplier=config["privacy"]["noise_multiplier"],
        epsilon=config["privacy"]["epsilon"],
        delta=config["privacy"]["delta"],
        tau0=config["communication"]["tau0"],
        beta=config["communication"]["beta"],
        device=device,
    )

    evaluator = Evaluator(device=device)
    # Use the validation loader from the first partition for per-round eval
    global_model = trainer.run(
        eval_loader=val_loaders[0],
        evaluator=evaluator,
    )

    # -----------------------------------------------------------------------
    # Final evaluation
    # -----------------------------------------------------------------------
    from torch.utils.data import ConcatDataset
    all_val = ConcatDataset(
        [ldr.dataset for ldr in val_loaders]
    )
    from torch.utils.data import DataLoader as DL
    final_loader = DL(all_val, batch_size=config["training"]["batch_size"],
                      shuffle=False,
                      num_workers=config["training"].get("num_workers", 4))
    metrics = evaluator.full_report(global_model, final_loader,
                                    compute_ci=True)

    # -----------------------------------------------------------------------
    # Save checkpoint and results
    # -----------------------------------------------------------------------
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_dir = Path(config.get("results_dir", "results")) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(global_model, ckpt_dir / f"neurosono_net_best_{run_id}.pth",
                    metadata={**metrics, "config": config,
                               "history": trainer.history})

    results_path = Path(config.get("results_dir", "results")) / "logs" \
                   / f"experiment_{run_id}.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump({"metrics": metrics, "history": trainer.history}, f, indent=2)
    logger.info("Results saved to %s", results_path)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NeuroSono-Net")
    parser.add_argument("--config", default="config/config.yaml",
                        help="Path to main config file")
    args = parser.parse_args()

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    setup_logging(cfg.get("log_level", "INFO"))
    results = train(cfg)
    print("\n=== Final Results ===")
    print(f"  Accuracy   : {results['accuracy']}%")
    print(f"  Sensitivity: {results['sensitivity']}%")
    print(f"  Specificity: {results['specificity']}%")
    print(f"  F1-Score   : {results['f1_score']}%")
    print(f"  AUC-ROC    : {results['auc_roc']}")
