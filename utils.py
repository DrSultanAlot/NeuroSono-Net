"""Utility functions — seeding, logging, checkpointing."""

import os
import random
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    """Fix all RNG seeds for reproducibility (paper uses seed=42)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def setup_logging(level: str = "INFO",
                  log_file: Optional[str] = None) -> None:
    handlers = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
    )


def save_checkpoint(model: nn.Module, path: Path,
                    metadata: Optional[dict] = None) -> None:
    """Save model weights and optional metadata dict."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": model.state_dict()}
    if metadata:
        payload["metadata"] = metadata
    torch.save(payload, path)
    logging.getLogger(__name__).info("Checkpoint saved → %s", path)


def load_checkpoint(model: nn.Module, path: str,
                    device: str = "cpu") -> dict:
    """Load model weights from checkpoint; return metadata if present."""
    payload = torch.load(path, map_location=device)
    model.load_state_dict(payload["state_dict"])
    return payload.get("metadata", {})


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
