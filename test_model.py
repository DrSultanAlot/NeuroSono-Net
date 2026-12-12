"""Unit tests for NeuroSono-Net model architecture."""

import pytest
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.model import (NeuroSonoNet, MultiScaleFeatureExtractor,
                        SpatialAttention, ChannelAttention,
                        AttentionGuidedClassifier, build_neurosononet)


@pytest.fixture
def model():
    return NeuroSonoNet(in_channels=1, branch_channels=32,
                        attention_dim=64, num_classes=5, reduction=8)


@pytest.fixture
def dummy_input():
    return torch.randn(2, 1, 224, 224)


class TestMultiScaleExtractor:
    def test_output_shape(self, dummy_input):
        extractor = MultiScaleFeatureExtractor(1, 32, 64)
        out = extractor(dummy_input)
        assert out.shape == (2, 32, 224, 224)

    def test_three_scales(self):
        extractor = MultiScaleFeatureExtractor(1, 32, 64)
        assert len(extractor.branches) == 3

    def test_kernel_sizes(self):
        extractor = MultiScaleFeatureExtractor(1, 32, 64)
        ks = [b.stem[0].kernel_size[0] for b in extractor.branches]
        assert ks == [3, 5, 7], f"Expected [3,5,7], got {ks}"


class TestAttention:
    def test_spatial_attention_shape(self):
        attn = SpatialAttention()
        x = torch.randn(2, 32, 56, 56)
        out = attn(x)
        assert out.shape == (2, 1, 56, 56)

    def test_spatial_attention_range(self):
        attn = SpatialAttention()
        x = torch.randn(2, 32, 56, 56)
        out = attn(x)
        assert out.min() >= 0.0 and out.max() <= 1.0, "Spatial attn must be in [0,1]"

    def test_channel_attention_shape(self):
        attn = ChannelAttention(channels=32, reduction=8)
        x = torch.randn(2, 32, 56, 56)
        out = attn(x)
        assert out.shape == (2, 32, 1, 1)

    def test_channel_attention_range(self):
        attn = ChannelAttention(channels=32, reduction=8)
        x = torch.randn(2, 32, 56, 56)
        out = attn(x)
        assert out.min() >= 0.0 and out.max() <= 1.0


class TestNeuroSonoNet:
    def test_forward_shape(self, model, dummy_input):
        logits, attended = model(dummy_input)
        assert logits.shape == (2, 5), f"Expected (2,5), got {logits.shape}"

    def test_attended_not_none(self, model, dummy_input):
        _, attended = model(dummy_input)
        assert attended is not None

    def test_num_classes_5(self, model, dummy_input):
        logits, _ = model(dummy_input)
        assert logits.shape[-1] == 5

    def test_parameter_count(self):
        # Paper reports 61.7M parameters for full model
        # Small fixture model will have fewer; just verify count > 0
        model = build_neurosononet({
            "in_channels": 1, "branch_channels": 64,
            "attention_dim": 128, "num_classes": 5, "reduction_ratio": 16
        })
        n_params = model.get_num_parameters()
        assert n_params > 0
        print(f"\n  Full model parameters: {n_params:,}")

    def test_grayscale_input(self, model):
        x = torch.randn(1, 1, 224, 224)
        logits, _ = model(x)
        assert logits.shape == (1, 5)

    def test_build_from_config(self):
        cfg = {"in_channels": 1, "branch_channels": 64,
               "attention_dim": 128, "num_classes": 5, "reduction_ratio": 16}
        model = build_neurosononet(cfg)
        x = torch.randn(2, 1, 224, 224)
        logits, _ = model(x)
        assert logits.shape == (2, 5)

    def test_softmax_probabilities(self, model, dummy_input):
        model.eval()
        with torch.no_grad():
            logits, _ = model(dummy_input)
            probs = torch.softmax(logits, dim=1)
        assert torch.allclose(probs.sum(dim=1),
                               torch.ones(2), atol=1e-5)
