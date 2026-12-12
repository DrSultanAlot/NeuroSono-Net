"""Unit tests for preprocessing and evaluation utilities."""

import pytest
import numpy as np
import torch
from PIL import Image
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.preprocessing import CLAHETransform, ZScoreNormalize, get_val_transforms
from src.evaluate import compute_metrics, bootstrap_ci, mcnemar_test


@pytest.fixture
def dummy_gray_image():
    arr = (np.random.rand(224, 224) * 255).astype(np.uint8)
    return Image.fromarray(arr)


@pytest.fixture
def dummy_predictions():
    np.random.seed(42)
    n = 500
    y_true = np.random.choice(5, n, p=[0.659, 0.115, 0.078, 0.085, 0.063])
    y_proba = np.random.dirichlet(np.ones(5), n)
    y_pred = y_proba.argmax(axis=1)
    return y_true, y_pred, y_proba


class TestPreprocessing:
    def test_clahe_output_type(self, dummy_gray_image):
        clahe = CLAHETransform()
        out = clahe(dummy_gray_image)
        assert isinstance(out, Image.Image)

    def test_clahe_preserves_size(self, dummy_gray_image):
        clahe = CLAHETransform()
        out = clahe(dummy_gray_image)
        assert out.size == dummy_gray_image.size

    def test_zscore_mean_near_zero(self, dummy_gray_image):
        pipeline = get_val_transforms(image_size=224)
        tensor = pipeline(dummy_gray_image)
        assert abs(tensor.mean().item()) < 0.1, \
            f"Mean after z-score should be ≈0, got {tensor.mean():.4f}"

    def test_zscore_std_near_one(self, dummy_gray_image):
        pipeline = get_val_transforms(image_size=224)
        tensor = pipeline(dummy_gray_image)
        assert abs(tensor.std().item() - 1.0) < 0.2, \
            f"Std after z-score should be ≈1, got {tensor.std():.4f}"

    def test_output_shape(self, dummy_gray_image):
        pipeline = get_val_transforms(image_size=224)
        tensor = pipeline(dummy_gray_image)
        assert tensor.shape == (1, 224, 224)

    def test_zscore_epsilon_stability(self):
        # Constant image — std=0; epsilon prevents div-by-zero
        constant = Image.fromarray(np.full((100, 100), 128, dtype=np.uint8))
        norm = ZScoreNormalize(epsilon=1e-8)
        t = torch.full((1, 100, 100), 0.5)
        out = norm(t)
        assert not torch.isnan(out).any(), "z-score produced NaN on constant image"


class TestEvaluation:
    def test_metrics_keys(self, dummy_predictions):
        y_true, y_pred, y_proba = dummy_predictions
        m = compute_metrics(y_true, y_pred, y_proba)
        for key in ["accuracy", "sensitivity", "specificity", "f1_score",
                    "auc_roc", "per_class", "confusion_matrix"]:
            assert key in m, f"Missing metric key: {key}"

    def test_per_class_count(self, dummy_predictions):
        y_true, y_pred, y_proba = dummy_predictions
        m = compute_metrics(y_true, y_pred, y_proba)
        assert len(m["per_class"]) == 5

    def test_accuracy_range(self, dummy_predictions):
        y_true, y_pred, y_proba = dummy_predictions
        m = compute_metrics(y_true, y_pred, y_proba)
        assert 0 <= m["accuracy"] <= 100

    def test_auc_range(self, dummy_predictions):
        y_true, y_pred, y_proba = dummy_predictions
        m = compute_metrics(y_true, y_pred, y_proba)
        assert 0 <= m["auc_roc"] <= 1

    def test_bootstrap_ci_structure(self, dummy_predictions):
        y_true, y_pred, y_proba = dummy_predictions
        ci = bootstrap_ci(y_true, y_pred, y_proba, n_bootstrap=100)
        assert "accuracy" in ci and "auc_roc" in ci
        lo, hi = ci["accuracy"]
        assert lo <= hi

    def test_mcnemar_identical_models(self, dummy_predictions):
        y_true, y_pred, _ = dummy_predictions
        result = mcnemar_test(y_true, y_pred, y_pred)
        assert result["statistic"] == 0.0

    def test_mcnemar_different_models(self, dummy_predictions):
        np.random.seed(99)
        y_true, y_pred_a, _ = dummy_predictions
        y_pred_b = np.random.choice(5, len(y_true))
        result = mcnemar_test(y_true, y_pred_a, y_pred_b)
        assert "statistic" in result and "p_value" in result
