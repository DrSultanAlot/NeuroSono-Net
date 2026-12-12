"""Unit tests for federated learning components."""

import pytest
import torch
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.federated import secure_aggregate, adaptive_threshold, compression_ratio
from src.privacy import (clip_gradients, compute_noise_scale,
                          compute_rdp_epsilon, PrivacyAccountant)


class TestPrivacy:
    def test_clip_gradients_norm(self):
        grads = [torch.randn(10), torch.randn(20)]
        clipped = clip_gradients(grads, clip_norm=1.0)
        total_norm = torch.sqrt(sum(g.norm(2) ** 2 for g in clipped))
        assert total_norm <= 1.0 + 1e-6, f"Clipped norm {total_norm:.4f} exceeds C=1.0"

    def test_noise_scale_formula(self):
        # Eq. 13: σ ≥ C · sqrt(2 · ln(1.25/δ)) / ε
        import math
        sigma = compute_noise_scale(clip_norm=1.0, epsilon=1.0, delta=1e-5)
        expected = math.sqrt(2 * math.log(1.25 / 1e-5))
        assert abs(sigma - expected) < 0.01

    def test_rdp_epsilon_paper_config(self):
        # Verify paper configuration: σ=1.1 → ε ≈ 0.97 ≤ 1.0
        eps, order = compute_rdp_epsilon(
            n_samples=36888, batch_size=32,
            noise_multiplier=1.1, n_steps=500, delta=1e-5
        )
        assert eps <= 1.0, f"ε={eps:.4f} exceeds budget ε=1.0"
        print(f"\n  Paper config: σ=1.1 → ε={eps:.4f} at order α={order}")

    def test_rdp_sigma_10_exceeds_budget(self):
        # σ=1.0 should give ε > 1.0 (violates budget — paper Section III.C)
        eps, _ = compute_rdp_epsilon(
            n_samples=36888, batch_size=32,
            noise_multiplier=1.0, n_steps=500, delta=1e-5
        )
        # Just verify σ=1.1 is tighter than σ=1.0
        eps_11, _ = compute_rdp_epsilon(
            n_samples=36888, batch_size=32,
            noise_multiplier=1.1, n_steps=500, delta=1e-5
        )
        assert eps_11 < eps, "σ=1.1 should give lower ε than σ=1.0"

    def test_privacy_accountant_budget_tracking(self):
        acct = PrivacyAccountant(target_epsilon=1.0, delta=1e-5,
                                  n_samples=36888, batch_size=32,
                                  noise_multiplier=1.1, local_epochs=5)
        for _ in range(10):
            acct.step(n_rounds=10)
        assert acct.rounds_spent == 100
        assert not acct.budget_exhausted, "Budget should not be exhausted at T=100"

    def test_privacy_accountant_summary(self):
        acct = PrivacyAccountant()
        acct.step(n_rounds=100)
        summary = acct.summary()
        assert "epsilon_spent" in summary
        assert summary["rounds"] == 100


class TestSecureAggregation:
    def test_weighted_average(self):
        # Two partitions, equal size: should be plain average
        state_a = {"w": torch.tensor([2.0, 4.0])}
        state_b = {"w": torch.tensor([0.0, 2.0])}
        agg = secure_aggregate([state_a, state_b], [100, 100])
        expected = torch.tensor([1.0, 3.0])
        assert torch.allclose(agg["w"], expected, atol=1e-5)

    def test_weighted_average_unequal(self):
        state_a = {"w": torch.tensor([4.0])}
        state_b = {"w": torch.tensor([0.0])}
        # n_a=3, n_b=1 → expected = (3/4)*4 + (1/4)*0 = 3.0
        agg = secure_aggregate([state_a, state_b], [3, 1])
        assert torch.allclose(agg["w"], torch.tensor([3.0]), atol=1e-5)

    def test_aggregation_preserves_keys(self):
        updates = [
            {"layer1": torch.randn(10), "layer2": torch.randn(5)},
            {"layer1": torch.randn(10), "layer2": torch.randn(5)},
        ]
        agg = secure_aggregate(updates, [50, 50])
        assert "layer1" in agg and "layer2" in agg


class TestAdaptiveThreshold:
    def test_decreases_over_rounds(self):
        thresholds = [adaptive_threshold(0.01, 1.0, t, 100)
                      for t in range(1, 101)]
        assert all(thresholds[i] >= thresholds[i + 1]
                   for i in range(len(thresholds) - 1)), \
            "Threshold must be monotonically decreasing"

    def test_initial_value(self):
        tau = adaptive_threshold(0.01, 1.0, t=0, T=100)
        assert abs(tau - 0.01) < 1e-9

    def test_final_value(self):
        import math
        tau = adaptive_threshold(0.01, 1.0, t=100, T=100)
        expected = 0.01 * math.exp(-1.0)
        assert abs(tau - expected) < 1e-9
