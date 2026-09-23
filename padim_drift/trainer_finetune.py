"""
trainer_finetune.py
-------------------
Partial fine-tuning of the feature extractor backbone to adapt to concept drift.

Approach:
  * Backbone is FROZEN — only lightweight adapter layers are trained.
  * Adapter: a small bottleneck Conv block inserted *after* each hooked layer,
    learning a residual correction Δf = Adapter(f).
  * Training signal: reconstruction loss (MSE) on drifted features vs.
    reference feature statistics — no labels needed.
  * EWC (Elastic Weight Consolidation) penalty prevents catastrophic forgetting.

Adaptation pipeline:
  1. Collect outlier feature vectors from DriftDetector.
  2. Feed them through Adapter layers, compute losses.
  3. Update ONLY Adapter weights.
  4. Re-fit PaDiM model on updated features (normal train + adapted outliers).

Edge considerations:
  * Adapters are tiny (bottleneck ratio 4×) — minimal parameter count.
  * Training runs for very few steps (default 20) to stay fast.
  * Gradient checkpointing is NOT needed given frozen backbone.
"""

from typing import List, Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam


# ──────────────────────────────────────────────
# Lightweight Adapter Module
# ──────────────────────────────────────────────

class ChannelAdapter(nn.Module):
    """
    Residual bottleneck adapter operating on a 1-D feature vector (after GAP).

    Architecture: Linear → ReLU → Linear  (bottleneck width = dim // 4)
    Output: input + residual  (preserves pre-drift behaviour initially)

    Args:
        dim: feature vector dimension
        bottleneck_ratio: compression factor for the hidden layer
    """

    def __init__(self, dim: int, bottleneck_ratio: int = 4):
        super().__init__()
        hidden = max(dim // bottleneck_ratio, 16)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
        )
        # Initialise to near-zero so adapter starts as identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


# ──────────────────────────────────────────────
# EWC Penalty Helper
# ──────────────────────────────────────────────

class EWCPenalty:
    """
    Elastic Weight Consolidation penalty to prevent catastrophic forgetting.

    Usage:
        ewc = EWCPenalty(adapter, dataloader)
        ewc.compute_fisher(...)
        loss += ewc_lambda * ewc.penalty(adapter)
    """

    def __init__(self, model: nn.Module, ewc_lambda: float = 500.0):
        self.ewc_lambda = ewc_lambda
        self.params_mean: Dict[str, torch.Tensor] = {}
        self.fisher: Dict[str, torch.Tensor] = {}
        # Save current weights as "important" reference
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.params_mean[name] = param.data.clone()
                self.fisher[name] = torch.zeros_like(param.data)

    def compute_fisher(
        self,
        model: nn.Module,
        data: List[torch.Tensor],
        device: str = "cpu",
    ):
        """
        Estimate Fisher information from a small dataset.
        data: list of (1, D) feature vectors.
        """
        model.train()
        for vec in data:
            vec = vec.to(device).unsqueeze(0) if vec.dim() == 1 else vec.to(device)
            out = model(vec)
            # Use L2 norm of output as a proxy loss for Fisher computation
            loss = out.pow(2).mean()
            model.zero_grad()
            loss.backward()
            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    self.fisher[name] += param.grad.data.pow(2)

        n = max(len(data), 1)
        for name in self.fisher:
            self.fisher[name] /= n

    def penalty(self, model: nn.Module) -> torch.Tensor:
        loss = torch.tensor(0.0)
        for name, param in model.named_parameters():
            if name in self.fisher:
                loss += (
                    self.fisher[name] * (param - self.params_mean[name]).pow(2)
                ).sum()
        return self.ewc_lambda * loss


# ──────────────────────────────────────────────
# Fine-Tuner
# ──────────────────────────────────────────────

class PartialFineTuner:
    """
    Manages adapter training and PaDiM re-fitting after drift.

    Args:
        feature_dim:    compressed feature dimension (C from extractor GAP)
        padim_model:    PaDiMModel instance to update after adaptation
        extractor:      FeatureExtractor instance (backbone stays frozen)
        lr:             learning rate for adapter
        n_steps:        number of gradient steps per adaptation round
        ewc_lambda:     EWC penalty weight (0 = disabled)
        device:         'cpu' or 'cuda'
    """

    def __init__(
        self,
        feature_dim: int,
        padim_model,
        extractor,
        lr: float = 1e-3,
        n_steps: int = 20,
        ewc_lambda: float = 500.0,
        device: str = "cpu",
    ):
        self.feature_dim = feature_dim
        self.padim_model = padim_model
        self.extractor = extractor
        self.lr = lr
        self.n_steps = n_steps
        self.ewc_lambda = ewc_lambda
        self.device = device

        # Build adapter (operates on GAP-compressed vectors)
        self.adapter = ChannelAdapter(dim=feature_dim).to(device)
        self.optimizer = Adam(self.adapter.parameters(), lr=lr)

        # EWC (initialised after first training run)
        self._ewc: Optional[EWCPenalty] = None

    # ──────────────────────────────────────────
    # Adaptation
    # ──────────────────────────────────────────

    def adapt(
        self,
        outlier_vecs: List[torch.Tensor],
        ref_mean: torch.Tensor,
        normal_vecs: Optional[List[torch.Tensor]] = None,
        verbose: bool = True,
    ):
        """
        Fine-tune adapter so that outlier features are mapped closer to
        the reference distribution mean, with EWC regularisation.

        Args:
            outlier_vecs: list of (D,) tensors from DriftDetector.
            ref_mean:     (D,) reference mean vector from DriftDetector.
            normal_vecs:  list of (D,) NORMAL reference vectors used to
                          estimate the Fisher information (the domain to
                          PRESERVE, per Kirkpatrick et al. 2017). When
                          omitted, falls back to computing Fisher over the
                          outlier vectors — the previous (inverted) recipe,
                          kept only for backward compatibility.
        """
        if not outlier_vecs:
            print("[FineTuner] No outlier vectors — skipping adaptation.")
            return

        ref = ref_mean.to(self.device)
        data = [v.to(self.device) for v in outlier_vecs]

        # Optionally compute Fisher before adapting (so EWC uses pre-adapt weights)
        if self.ewc_lambda > 0:
            if self._ewc is None:
                self._ewc = EWCPenalty(self.adapter, ewc_lambda=self.ewc_lambda)
            if normal_vecs:
                fisher_data = [v.to(self.device) for v in normal_vecs]
            else:
                fisher_data = data
                if verbose:
                    print("[FineTuner] WARN: Fisher computed over outlier "
                          "vectors (no normal_vecs given) — protects the "
                          "wrong domain; pass normal reference vectors.")
            self._ewc.compute_fisher(self.adapter, fisher_data, device=self.device)
            # Update the reference weights AFTER Fisher computation
            for name, param in self.adapter.named_parameters():
                if param.requires_grad:
                    self._ewc.params_mean[name] = param.data.clone()

        self.adapter.train()
        for step in range(self.n_steps):
            total_loss = torch.tensor(0.0, device=self.device)

            for vec in data:
                x = vec.unsqueeze(0) if vec.dim() == 1 else vec   # (1, D)
                adapted = self.adapter(x)                          # (1, D)
                # Pull adapted feature towards reference mean
                recon_loss = F.mse_loss(adapted, ref.unsqueeze(0))
                total_loss = total_loss + recon_loss

            total_loss = total_loss / len(data)

            # EWC penalty
            if self._ewc is not None:
                ewc_loss = self._ewc.penalty(self.adapter)
                total_loss = total_loss + ewc_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            # Clip gradients — stability on edge
            torch.nn.utils.clip_grad_norm_(self.adapter.parameters(), max_norm=1.0)
            self.optimizer.step()

            if verbose and (step + 1) % 5 == 0:
                print(f"  [Adapt] step {step+1}/{self.n_steps}  loss={total_loss.item():.5f}")

        self.adapter.eval()

    def apply_adapter(self, vec: torch.Tensor) -> torch.Tensor:
        """
        Transform a compressed feature vector through the adapter.
        Args:
            vec: (D,) or (B, D)
        Returns:
            adapted: same shape
        """
        single = vec.dim() == 1
        if single:
            vec = vec.unsqueeze(0)
        with torch.no_grad():
            out = self.adapter(vec.to(self.device))
        return out.squeeze(0) if single else out

    def refit_padim(
        self,
        original_features: List[torch.Tensor],
        outlier_features: Optional[List[torch.Tensor]] = None,
        verbose: bool = True,
    ):
        """
        Re-fit the PaDiM Gaussian model after adaptation.
        Combines original training features (for stability) with
        adapted outlier features (for drift coverage).

        Args:
            original_features: list of (1, C, H, W) tensors from normal training.
            outlier_features:  list of (1, C, H, W) tensors from drifted data.
        """
        combined = list(original_features)
        if outlier_features:
            combined.extend(outlier_features)

        self.padim_model.fit(combined, verbose=verbose)

    # ──────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────

    def save_adapter(self, path: str):
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.adapter.state_dict(), path)
        print(f"[FineTuner] Adapter saved → {path}")

    def load_adapter(self, path: str):
        self.adapter.load_state_dict(
            torch.load(path, map_location=self.device, weights_only=True)
        )
        print(f"[FineTuner] Adapter loaded ← {path}")


# ──────────────────────────────────────────────
# Quick smoke-test
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import torch

    D = 448   # feature_dim for ResNet18 extractor
    ref_mean = torch.zeros(D)
    outliers = [torch.randn(D) + 3.0 for _ in range(10)]

    adapter = ChannelAdapter(dim=D)
    opt = Adam(adapter.parameters(), lr=1e-3)

    for step in range(10):
        loss = sum(F.mse_loss(adapter(v.unsqueeze(0)), ref_mean.unsqueeze(0)) for v in outliers)
        loss = loss / len(outliers)
        opt.zero_grad()
        loss.backward()
        opt.step()

    print(f"[FineTuner smoke test] Final loss: {loss.item():.5f}")
