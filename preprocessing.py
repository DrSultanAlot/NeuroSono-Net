"""
Image Preprocessing for NeuroSono-Net
======================================
Implements Equation 1 and the CLAHE step described in Section III.A:

  1. CLAHE (contrast-limited adaptive histogram equalization) for
     low-SNR ultrasound images [Reference 30 — Singh et al. 2020].
     Selected over non-local means (O(n²)) and hybrid median bilateral
     filtering for its O(n) complexity, critical for real-time NICU use.

  2. z-score normalization:
       x_norm = (x − μ_x) / (σ_x + ε₀),   ε₀ = 1×10⁻⁸  (Eq. 1)

All transforms are composable with torchvision.transforms.
"""

import numpy as np
import cv2
import torch
from torchvision import transforms
from PIL import Image
from typing import Union, Tuple


# ---------------------------------------------------------------------------
# CLAHE  (Reference 30)
# ---------------------------------------------------------------------------

class CLAHETransform:
    """Apply CLAHE to a grayscale or RGB PIL Image.

    Args:
        clip_limit: Threshold for contrast limiting (default 2.0).
        tile_grid_size: Size of grid for histogram equalization (default 8×8).
    """

    def __init__(self, clip_limit: float = 2.0,
                 tile_grid_size: Tuple[int, int] = (8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit,
                                     tileGridSize=tile_grid_size)

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img)
        if arr.ndim == 3:
            # Convert to LAB, apply CLAHE to L channel, convert back
            lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
            arr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            arr = self.clahe.apply(arr)
        return Image.fromarray(arr)

    def __repr__(self):
        return (f"CLAHETransform(clip_limit={self.clahe.getClipLimit()}, "
                f"tile_grid_size={self.clahe.getTilesGridSize()})")


# ---------------------------------------------------------------------------
# z-score normalization  (Equation 1)
# ---------------------------------------------------------------------------

class ZScoreNormalize:
    """Per-image z-score normalization (Equation 1).

    x_norm = (x − μ_x) / (σ_x + ε₀)

    Applied to a torch.Tensor image [C, H, W] in float32.

    Args:
        epsilon: Numerical stability constant ε₀ (default 1×10⁻⁸).
    """

    def __init__(self, epsilon: float = 1e-8):
        self.epsilon = epsilon

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        mu = tensor.mean()
        sigma = tensor.std()
        return (tensor - mu) / (sigma + self.epsilon)

    def __repr__(self):
        return f"ZScoreNormalize(epsilon={self.epsilon})"


# ---------------------------------------------------------------------------
# Standard transform pipelines
# ---------------------------------------------------------------------------

def get_train_transforms(image_size: int = 224,
                         clip_limit: float = 2.0) -> transforms.Compose:
    """Training pipeline: CLAHE → resize → augment → tensor → z-score."""
    return transforms.Compose([
        CLAHETransform(clip_limit=clip_limit),
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),          # [0, 1] float32
        ZScoreNormalize(epsilon=1e-8),
    ])


def get_val_transforms(image_size: int = 224,
                       clip_limit: float = 2.0) -> transforms.Compose:
    """Validation/test pipeline: CLAHE → resize → tensor → z-score."""
    return transforms.Compose([
        CLAHETransform(clip_limit=clip_limit),
        transforms.Resize((image_size, image_size)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        ZScoreNormalize(epsilon=1e-8),
    ])


if __name__ == "__main__":
    # Smoke test with a synthetic image
    dummy_pil = Image.fromarray(
        (np.random.rand(224, 224) * 255).astype(np.uint8)
    )
    pipeline = get_train_transforms()
    tensor = pipeline(dummy_pil)
    print(f"Output shape : {tensor.shape}")
    print(f"Mean         : {tensor.mean():.6f}  (should ≈ 0)")
    print(f"Std          : {tensor.std():.6f}  (should ≈ 1)")
