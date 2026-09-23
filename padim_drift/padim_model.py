"""
padim_model.py
--------------
PaDiM (Patch Distribution Modeling) implementation.

For each spatial position (i, j) in the feature grid, a multivariate
Gaussian N(μ_ij, Σ_ij) is fitted from training features.
Anomaly score = Mahalanobis distance between test feature vector and
                the local Gaussian.

Edge optimisation notes:
  * Covariance is regularised (+ ε·I) to avoid singularities.
  * Optional dimension reduction via random projection (PaDiM paper trick)
    to cut channels before fitting – saves memory and speeds up inference.
  * Models are saved/loaded as plain torch tensors (no pickle overhead).
"""

import math
import os
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm


class PaDiMModel:
    """
    Fits and evaluates a per-pixel Gaussian model over feature maps.

    Args:
        n_channels:    total feature channels from FeatureExtractor
        spatial_size:  (H, W) of the feature grid
        reduce_dim:    if > 0, randomly project channels down to this size
        reg_coeff:     regularisation added to covariance diagonal (ε·I)
        device:        'cpu' or 'cuda'
    """

    def __init__(
        self,
        n_channels: int,
        spatial_size: Tuple[int, int] = (56, 56),
        reduce_dim: int = 100,
        reg_coeff: float = 0.01,
        device: str = "cpu",
    ):
        self.n_channels = n_channels
        self.spatial_size = spatial_size
        self.reduce_dim = reduce_dim if reduce_dim > 0 else n_channels
        self.reg_coeff = reg_coeff
        self.device = device

        H, W = spatial_size
        self.H = H
        self.W = W
        self.N = H * W  # total spatial positions

        # Random projection matrix: (n_channels → reduce_dim)
        # Fixed seed for reproducibility
        torch.manual_seed(42)
        self.proj_matrix: Optional[torch.Tensor] = None
        if reduce_dim > 0 and reduce_dim < n_channels:
            self.proj_matrix = torch.randn(n_channels, reduce_dim, device=device)
            self.proj_matrix /= math.sqrt(reduce_dim)

        # Gaussian parameters — filled during fit()
        # mean: (N, D), cov_inv: (N, D, D)  where D = reduce_dim
        self.mean: Optional[torch.Tensor] = None
        self.cov_inv: Optional[torch.Tensor] = None

    # ──────────────────────────────────────────
    # Fitting
    # ──────────────────────────────────────────

    def fit(self, feature_list: list[torch.Tensor], verbose: bool = True):
        """
        Build the Gaussian model from a list of feature tensors.

        Args:
            feature_list: list of (1, C, H, W) or (B, C, H, W) tensors
                          collected over training images.
        """
        # Stack all features → (total_images, C, H, W)
        all_features = torch.cat(feature_list, dim=0).to(self.device)  # (N_imgs, C, H, W)
        n_imgs, C, H, W = all_features.shape
        assert C == self.n_channels, f"Expected {self.n_channels} channels, got {C}"

        # Reshape to (N_pixels, n_imgs, C): per-spatial-position
        # all_features: (n_imgs, C, H*W)
        feat = all_features.view(n_imgs, C, -1)        # (n_imgs, C, N)
        feat = feat.permute(2, 0, 1)                   # (N, n_imgs, C)

        # Random projection
        if self.proj_matrix is not None:
            feat = feat @ self.proj_matrix             # (N, n_imgs, D)
        D = feat.shape[-1]

        # Mean per spatial position
        mean = feat.mean(dim=1)                        # (N, D)

        # Covariance per spatial position (memory-efficient loop)
        N_pix = feat.shape[0]
        cov_inv = torch.zeros(N_pix, D, D, device=self.device)

        # Process in chunks to avoid OOM on edge devices
        chunk = 512
        if verbose:
            it = tqdm(range(0, N_pix, chunk), desc="Fitting Gaussians", unit="chunk")
        else:
            it = range(0, N_pix, chunk)

        for start in it:
            end = min(start + chunk, N_pix)
            x = feat[start:end]                        # (chunk, n_imgs, D)
            mu = mean[start:end].unsqueeze(1)          # (chunk, 1, D)
            diff = x - mu                              # (chunk, n_imgs, D)
            # cov = (1/n) * diff^T @ diff  →  (chunk, D, D)
            cov_chunk = torch.bmm(diff.permute(0, 2, 1), diff) / n_imgs
            # Regularise
            eye = torch.eye(D, device=self.device).unsqueeze(0)
            cov_chunk += self.reg_coeff * eye
            # Invert
            cov_inv[start:end] = torch.linalg.inv(cov_chunk)

        self.mean = mean          # (N, D)
        self.cov_inv = cov_inv    # (N, D, D)

        if verbose:
            print(f"[PaDiM] Fitted {N_pix} spatial positions, D={D}, n_imgs={n_imgs}")

    # ──────────────────────────────────────────
    # Scoring
    # ──────────────────────────────────────────

    def score(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute per-pixel Mahalanobis distance anomaly map.

        Args:
            features: (1, C, H, W) feature tensor for a single image.

        Returns:
            score_map: (1, 1, H, W) anomaly score map (higher = more anomalous)
        """
        assert self.mean is not None, "Call fit() before score()."
        features = features.to(self.device)             # (1, C, H, W)
        B, C, H, W = features.shape
        assert B == 1, "score() expects a single image (B=1)."

        feat = features.view(C, -1).T                   # (N, C)
        if self.proj_matrix is not None:
            feat = feat @ self.proj_matrix              # (N, D)

        diff = feat - self.mean                         # (N, D)
        # Mahalanobis: sqrt( diff @ Σ^{-1} @ diff^T )  per pixel
        # Vectorised: m_i = (diff_i)^T Σ_i^{-1} diff_i
        tmp = torch.bmm(diff.unsqueeze(1), self.cov_inv)   # (N, 1, D)
        dist = torch.bmm(tmp, diff.unsqueeze(2))            # (N, 1, 1)
        dist = dist.squeeze().clamp(min=0).sqrt()           # (N,)

        score_map = dist.view(1, 1, H, W)               # (1, 1, H, W)
        return score_map

    def score_batch(self, features: torch.Tensor) -> torch.Tensor:
        """
        Score a batch. Returns (B, 1, H, W).
        Calls score() per image to keep memory low on edge devices.
        """
        return torch.cat([self.score(features[i:i+1]) for i in range(features.shape[0])], dim=0)

    # ──────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────

    def save(self, path: str):
        """Save model parameters to a .pt file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "mean": self.mean.cpu(),
            "cov_inv": self.cov_inv.cpu(),
            "proj_matrix": self.proj_matrix.cpu() if self.proj_matrix is not None else None,
            "config": {
                "n_channels": self.n_channels,
                "spatial_size": self.spatial_size,
                "reduce_dim": self.reduce_dim,
                "reg_coeff": self.reg_coeff,
            },
        }, path)
        print(f"[PaDiM] Model saved → {path}")

    def load(self, path: str):
        """Load model parameters from a .pt file."""
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.mean = ckpt["mean"].to(self.device)
        self.cov_inv = ckpt["cov_inv"].to(self.device)
        if ckpt["proj_matrix"] is not None:
            self.proj_matrix = ckpt["proj_matrix"].to(self.device)
        cfg = ckpt["config"]
        self.n_channels = cfg["n_channels"]
        self.spatial_size = cfg["spatial_size"]
        self.H, self.W = self.spatial_size
        self.N = self.H * self.W
        self.reduce_dim = cfg["reduce_dim"]
        self.reg_coeff = cfg["reg_coeff"]
        print(f"[PaDiM] Model loaded ← {path}")

    @classmethod
    def from_file(cls, path: str, device: str = "cpu") -> "PaDiMModel":
        ckpt = torch.load(path, map_location=device, weights_only=True)
        cfg = ckpt["config"]
        obj = cls(
            n_channels=cfg["n_channels"],
            spatial_size=cfg["spatial_size"],
            reduce_dim=cfg["reduce_dim"],
            reg_coeff=cfg["reg_coeff"],
            device=device,
        )
        obj.mean = ckpt["mean"].to(device)
        obj.cov_inv = ckpt["cov_inv"].to(device)
        if ckpt["proj_matrix"] is not None:
            obj.proj_matrix = ckpt["proj_matrix"].to(device)
        return obj


# ──────────────────────────────────────────────
# Quick smoke-test
# ──────────────────────────────────────────────

if __name__ == "__main__":
    from .feature_extractor import FeatureExtractor

    extractor = FeatureExtractor(backbone_name="resnet18", output_size=(56, 56))
    model = PaDiMModel(n_channels=extractor.total_channels, reduce_dim=100)

    # Simulate 5 training images
    features = [extractor.extract(torch.randn(1, 3, 224, 224)) for _ in range(5)]
    model.fit(features)

    # Score one test image
    test_feat = extractor.extract(torch.randn(1, 3, 224, 224))
    score_map = model.score(test_feat)
    print(f"[PaDiM] Score map shape: {score_map.shape}, max: {score_map.max():.3f}")
