"""
Evaluation Metrics for NeuroSono-Net
======================================
Computes all metrics reported in Tables 2, 3, 7, 8, 9 and 10:
  - Accuracy, Sensitivity (Recall), Specificity, Weighted F1-Score
  - AUC-ROC (one-vs-rest macro-average, as described in paper)
  - Per-class Precision, Recall, F1, Specificity, AUC-ROC
  - 95% CI via stratified bootstrap resampling (B=1,000 iterations)
  - McNemar's test vs. a reference model

All aggregate metrics are weighted averages proportional to class
frequency, consistent with Table 2 and Table 3 reporting.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    accuracy_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, precision_score,
    classification_report,
)
from sklearn.preprocessing import label_binarize
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

NUM_CLASSES = 5
CLASS_NAMES = ["Normal", "IVH Grade I-II", "IVH Grade III-IV",
               "PVL", "Hydrocephalus"]


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_predictions(model: nn.Module, loader: DataLoader,
                    device: str = "cuda") -> Tuple[np.ndarray, np.ndarray,
                                                    np.ndarray]:
    """Run model on loader and return (y_true, y_pred, y_proba).

    Args:
        model: Trained NeuroSonoNet (or any model with same interface).
        loader: DataLoader (test or validation).
        device: Torch device string.

    Returns:
        y_true  : [N] integer ground-truth labels
        y_pred  : [N] integer predicted labels
        y_proba : [N, C] softmax probability scores
    """
    model.eval()
    model.to(device)
    all_true, all_pred, all_proba = [], [], []

    for images, labels in loader:
        images = images.to(device)
        logits, _ = model(images)
        proba = torch.softmax(logits, dim=1).cpu().numpy()
        pred = proba.argmax(axis=1)
        all_true.extend(labels.numpy())
        all_pred.extend(pred)
        all_proba.extend(proba)

    return (np.array(all_true),
            np.array(all_pred),
            np.array(all_proba))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_proba: np.ndarray,
                    class_names: List[str] = CLASS_NAMES) -> Dict:
    """Compute full metric suite reported in Tables 2 and 3.

    Aggregate metrics (accuracy, sensitivity, specificity, F1, AUC-ROC)
    are weighted averages proportional to class frequency.

    Per-class specificity is computed as TN / (TN + FP) via the
    multi-class confusion matrix.

    Returns:
        Dict with keys: accuracy, sensitivity, specificity, f1_score,
        auc_roc, per_class (list of per-class metric dicts).
    """
    # Aggregate (weighted)
    accuracy = accuracy_score(y_true, y_pred) * 100

    sensitivity = recall_score(y_true, y_pred, average="weighted",
                               zero_division=0) * 100

    f1 = f1_score(y_true, y_pred, average="weighted",
                  zero_division=0) * 100

    # One-vs-rest AUC-ROC (macro average, OvR — paper Section IV.B)
    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
    auc = roc_auc_score(y_bin, y_proba, average="macro",
                        multi_class="ovr")

    # Specificity: weighted average of per-class TN/(TN+FP)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    per_class_spec = []
    for c in range(NUM_CLASSES):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        spec = tn / (tn + fp + 1e-12) * 100
        per_class_spec.append(spec)
    class_counts = np.bincount(y_true, minlength=NUM_CLASSES)
    specificity = np.average(per_class_spec,
                             weights=class_counts / class_counts.sum())

    # Per-class metrics
    prec_per = precision_score(y_true, y_pred, average=None,
                               zero_division=0)
    rec_per = recall_score(y_true, y_pred, average=None,
                           zero_division=0)
    f1_per = f1_score(y_true, y_pred, average=None, zero_division=0)

    per_class_auc = []
    for c in range(NUM_CLASSES):
        auc_c = roc_auc_score(y_bin[:, c], y_proba[:, c])
        per_class_auc.append(auc_c)

    per_class_metrics = []
    for c in range(NUM_CLASSES):
        n_samples = int(class_counts[c])
        per_class_metrics.append({
            "class": class_names[c],
            "n_samples": n_samples,
            "precision": round(prec_per[c] * 100, 1),
            "recall": round(rec_per[c] * 100, 1),
            "f1": round(f1_per[c] * 100, 1),
            "specificity": round(per_class_spec[c], 1),
            "auc_roc": round(per_class_auc[c], 3),
        })

    return {
        "accuracy": round(accuracy, 1),
        "sensitivity": round(sensitivity, 1),
        "specificity": round(specificity, 1),
        "f1_score": round(f1, 1),
        "auc_roc": round(auc, 3),
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
    }


# ---------------------------------------------------------------------------
# 95% Confidence intervals via stratified bootstrap  (Table 2 footnote)
# ---------------------------------------------------------------------------

def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray,
                 y_proba: np.ndarray,
                 n_bootstrap: int = 1000,
                 alpha: float = 0.05,
                 seed: int = 42) -> Dict[str, Tuple[float, float]]:
    """Stratified bootstrap 95% CI for accuracy and AUC-ROC.

    Method (paper): Stratified resampling with replacement, B=1,000
    iterations. CI bounds: 2.5th and 97.5th percentiles.

    Returns:
        Dict mapping metric name → (lower_95, upper_95).
    """
    rng = np.random.RandomState(seed)
    classes = np.unique(y_true)
    acc_boot, auc_boot = [], []
    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))

    for _ in range(n_bootstrap):
        # Stratified resampling
        idx = []
        for c in classes:
            c_idx = np.where(y_true == c)[0]
            idx.extend(rng.choice(c_idx, size=len(c_idx), replace=True))
        idx = np.array(idx)

        acc_boot.append(accuracy_score(y_true[idx], y_pred[idx]) * 100)
        try:
            auc_boot.append(
                roc_auc_score(y_bin[idx], y_proba[idx],
                              average="macro", multi_class="ovr")
            )
        except ValueError:
            pass

    lo, hi = alpha / 2, 1 - alpha / 2
    return {
        "accuracy": (round(np.percentile(acc_boot, lo * 100), 1),
                     round(np.percentile(acc_boot, hi * 100), 1)),
        "auc_roc": (round(np.percentile(auc_boot, lo * 100), 3),
                    round(np.percentile(auc_boot, hi * 100), 3)),
    }


# ---------------------------------------------------------------------------
# McNemar's test  (Table 2 footnote)
# ---------------------------------------------------------------------------

def mcnemar_test(y_true: np.ndarray, y_pred_a: np.ndarray,
                 y_pred_b: np.ndarray) -> Dict:
    """McNemar's test comparing two models on the same test set.

    Paper: χ²(1) = 47.3, p < 0.001 for NeuroSono-Net vs MOON+ConvNeXt.

    Args:
        y_true: Ground truth labels.
        y_pred_a: Predictions from model A (NeuroSono-Net).
        y_pred_b: Predictions from model B (baseline).

    Returns:
        Dict with statistic, p_value, and interpretation.
    """
    from scipy.stats import chi2

    correct_a = (y_pred_a == y_true)
    correct_b = (y_pred_b == y_true)

    # Contingency table
    b = np.sum(correct_a & ~correct_b)   # A correct, B wrong
    c = np.sum(~correct_a & correct_b)   # A wrong, B correct

    # Continuity-corrected McNemar statistic
    if b + c == 0:
        return {"statistic": 0.0, "p_value": 1.0, "n_discordant": 0}

    statistic = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - chi2.cdf(statistic, df=1)

    return {
        "statistic": round(statistic, 1),
        "p_value": round(p_value, 4),
        "n_discordant": int(b + c),
        "b": int(b),
        "c": int(c),
        "significant": p_value < 0.001,
    }


# ---------------------------------------------------------------------------
# Evaluator class (used by FederatedTrainer)
# ---------------------------------------------------------------------------

class Evaluator:
    """Convenience wrapper called per federated round."""

    def __init__(self, device: str = "cuda"):
        self.device = device

    def evaluate(self, model: nn.Module,
                 loader: DataLoader) -> Dict:
        y_true, y_pred, y_proba = get_predictions(model, loader, self.device)
        return compute_metrics(y_true, y_pred, y_proba)

    def full_report(self, model: nn.Module,
                    loader: DataLoader,
                    compute_ci: bool = True) -> Dict:
        y_true, y_pred, y_proba = get_predictions(model, loader, self.device)
        metrics = compute_metrics(y_true, y_pred, y_proba)
        if compute_ci:
            ci = bootstrap_ci(y_true, y_pred, y_proba)
            metrics["ci"] = ci
        return metrics


if __name__ == "__main__":
    # Smoke test
    np.random.seed(42)
    n = 7378
    y_true = np.random.choice(5, n, p=[0.659, 0.115, 0.078, 0.085, 0.063])
    y_proba = np.random.dirichlet(np.ones(5), n)
    y_pred = y_proba.argmax(axis=1)
    m = compute_metrics(y_true, y_pred, y_proba)
    print(f"Accuracy  : {m['accuracy']}%")
    print(f"AUC-ROC   : {m['auc_roc']}")
    for pc in m["per_class"]:
        print(f"  {pc['class']:20s}  recall={pc['recall']}%")
