"""
inference_pipeline.py
---------------------
End-to-end pipeline integrating:
  1. Feature extraction (FeatureExtractor)
  2. Anomaly scoring (PaDiMModel)
  3. Drift detection (DriftDetector)
  4. Partial fine-tuning on detected drift (PartialFineTuner)

Designed for streaming inference at batch_size=1 on edge devices.

Usage:
    pipeline = InferencePipeline.build(
        backbone="resnet18",
        model_dir="checkpoints/",
        device="cpu",
    )
    # Training phase
    pipeline.train(train_image_dir="data/mvtec_ad/bottle/train/good/")
    pipeline.save("checkpoints/bottle/")

    # Inference phase (streaming)
    result = pipeline.infer(image_path="test.png")
    print(result)
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .feature_extractor import FeatureExtractor, get_transform
from .padim_model import PaDiMModel
from .drift_detector import DriftDetector, DriftResult
from .trainer_finetune import PartialFineTuner


# ──────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────

@dataclass
class InferenceResult:
    image_path: str
    anomaly_score: float           # scalar: max of score map
    anomaly_map: torch.Tensor      # (1, 1, H, W) upsampled to input size
    drift_result: DriftResult      # resultado completo por camada
    adapted: bool = False          # True se o modelo foi adaptado nesta chamada

    @property
    def drift_detected(self) -> bool:
        return self.drift_result.is_drift

    @property
    def drift_distance(self) -> float:
        return self.drift_result.combined_score

    def __str__(self):
        flag = 'DRIFT' if self.drift_result.is_drift else 'OK   '
        layers_str = "  ".join(
            f"{l}={d:.2f}" for l, d in self.drift_result.layer_distances.items()
        )
        drift_info = ""
        if self.drift_result.drift_layers:
            drift_info = f"  -> {'; '.join(self.drift_result.drift_layers)}"
        return (
            f"[{flag}] anomaly={self.anomaly_score:.3f}  "
            f"drift={self.drift_result.combined_score:.3f}"
            f"(thr={self.drift_result.threshold:.3f})  "
            f"[{layers_str}]{drift_info}  "
            f"adapted={self.adapted}  "
            f"| {Path(self.image_path).name}"
        )


# ──────────────────────────────────────────────
# Pipeline
# ──────────────────────────────────────────────

class InferencePipeline:
    """
    Full inference pipeline for edge anomaly detection with drift adaptation.

    Args:
        extractor:          FeatureExtractor instance
        padim:              PaDiMModel instance
        detector:           DriftDetector instance
        finetuner:          PartialFineTuner instance
        img_size:           input image size (single int, square)
        output_size:        spatial size of feature grid
        adapt_every:        adapt model after this many drift detections
        adapt_top_k:        number of top outliers used for adaptation
        device:             'cpu' or 'cuda'
    """

    def __init__(
        self,
        extractor: FeatureExtractor,
        padim: PaDiMModel,
        detector: DriftDetector,
        finetuner: PartialFineTuner,
        img_size: int = 224,
        output_size: Tuple[int, int] = (56, 56),
        adapt_every: int = 10,
        adapt_top_k: int = 20,
        device: str = "cpu",
    ):
        self.extractor = extractor
        self.padim = padim
        self.detector = detector
        self.finetuner = finetuner
        self.img_size = img_size
        self.output_size = output_size
        self.adapt_every = adapt_every
        self.adapt_top_k = adapt_top_k
        self.device = device

        self.transform = get_transform(img_size)
        self._drift_count: int = 0
        self._train_features: List[torch.Tensor] = []   # store for re-fit

    # ──────────────────────────────────────────
    # Factory
    # ──────────────────────────────────────────

    @classmethod
    def build(
        cls,
        backbone: str = "resnet18",
        img_size: int = 224,
        output_size: Tuple[int, int] = (56, 56),
        reduce_dim: int = 100,
        proj_dim: int = 32,
        window_size: int = 30,
        adapt_every: int = 10,
        adapt_top_k: int = 20,
        device: str = "cpu",
        model_dir: Optional[str] = None,
    ) -> "InferencePipeline":
        """
        Instantiate all sub-components with compatible dimensions.
        Optionally load saved checkpoints from model_dir.
        """
        extractor = FeatureExtractor(
            backbone_name=backbone,
            output_size=output_size,
            device=device,
        )
        C = extractor.total_channels

        padim = PaDiMModel(
            n_channels=C,
            spatial_size=output_size,
            reduce_dim=reduce_dim,
            device=device,
        )

        # DriftDetector recebe o dict {layer_name: n_channels} para
        # monitorar cada camada intermediária separadamente.
        # Os vetores de outlier têm dimensão proj_dim (após projeção aleatória)
        detector = DriftDetector(
            layer_channels=extractor.get_layer_channels(),
            proj_dim=proj_dim,
            window_size=window_size,
            device=device,
        )

        # Adapter treinado sobre vetores proj_dim (mesma dim que os outliers)
        finetuner = PartialFineTuner(
            feature_dim=proj_dim,
            padim_model=padim,
            extractor=extractor,
            device=device,
        )

        pipeline = cls(
            extractor=extractor,
            padim=padim,
            detector=detector,
            finetuner=finetuner,
            img_size=img_size,
            output_size=output_size,
            adapt_every=adapt_every,
            adapt_top_k=adapt_top_k,
            device=device,
        )

        if model_dir and os.path.isdir(model_dir):
            pipeline.load(model_dir)

        return pipeline

    # ──────────────────────────────────────────
    # Training phase
    # ──────────────────────────────────────────

    def train(self, train_image_dir: str, verbose: bool = True):
        """
        Full training pipeline:
          1. Extract features from all training images.
          2. Fit PaDiM Gaussian model.
          3. Build drift detector reference distribution.

        Args:
            train_image_dir: path to directory with normal training images (.png/.jpg)
        """
        image_paths = self._collect_images(train_image_dir)
        assert len(image_paths) > 0, f"No images found in {train_image_dir}"

        if verbose:
            print(f"[Pipeline] Training on {len(image_paths)} images from {train_image_dir}")

        concat_features = []   # (1, C_total, H, W) para PaDiM
        per_layer_features = []  # [{layer: (1,C,H,W)}] para DriftDetector

        for path in image_paths:
            concat, per_layer = self._extract_both(path)
            concat_features.append(concat)
            per_layer_features.append(per_layer)

        self._train_features = concat_features

        # Fit PaDiM com features concatenadas (detecção de anomalia por pixel)
        self.padim.fit(concat_features, verbose=verbose)

        # Drift detector: uma Gaussiana por camada intermediária
        self.detector.build_reference(per_layer_features, verbose=verbose)

        if verbose:
            print("[Pipeline] Training complete.")

    # ──────────────────────────────────────────
    # Inference phase (streaming, batch=1)
    # ──────────────────────────────────────────

    def infer(self, image_path: str, verbose: bool = False) -> InferenceResult:
        """
        Processa uma imagem end-to-end.
        - Extrai features concatenadas (PaDiM) E por camada (DriftDetector)
        - Computa mapa de anomalia (Mahalanobis por pixel)
        - Computa distâncias de drift por camada intermediária
        - Dispara adaptação parcial se drift acumulado > adapt_every
        """
        concat_feat, per_layer_feat = self._extract_both(image_path)

        # ── Anomaly score (PaDiM) ─────────────────────────────
        score_map = self.padim.score(concat_feat)      # (1, 1, H, W)
        score_map_up = F.interpolate(
            score_map,
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        )
        anomaly_score = float(score_map.max().item())

        # ── Drift detection por camada intermediária ──────────
        # Aplica o adapter (treinado em _run_adaptation) na camada mais
        # semântica antes do Mahalanobis, para que a adaptação de fato
        # influencie o score em vez de apenas resetar a janela.
        drift_result = self.detector.update(
            per_layer_feat,
            adapter=self.finetuner.apply_adapter,
            adapter_layer=self.detector.layer_names[-1],
        )

        adapted = False
        if drift_result.is_drift:
            self._drift_count += 1
            if verbose:
                print(
                    f"[Pipeline] Drift #{self._drift_count}  "
                    f"combined={drift_result.combined_score:.3f}  "
                    f"camadas: {drift_result.drift_layers}"
                )
            if self._drift_count % self.adapt_every == 0:
                adapted = True
                self._run_adaptation(verbose=verbose)

        return InferenceResult(
            image_path=image_path,
            anomaly_score=anomaly_score,
            anomaly_map=score_map_up.cpu(),
            drift_result=drift_result,
            adapted=adapted,
        )

    def infer_batch(self, image_paths: List[str], verbose: bool = True) -> List[InferenceResult]:
        """Processes a list of images sequentially (edge-safe)."""
        results = []
        for path in image_paths:
            result = self.infer(path, verbose=verbose)
            if verbose:
                print(result)
            results.append(result)
        return results

    # ──────────────────────────────────────────
    # Adaptation
    # ──────────────────────────────────────────

    def _run_adaptation(self, verbose: bool = True):
        if verbose:
            print("[Pipeline] Iniciando ajuste fino parcial (partial fine-tuning)...")

        # Usa outliers da camada mais semântica (layer3) como pseudo-dados
        outlier_vecs = self.detector.get_top_outliers_combined(n=self.adapt_top_k)
        if not outlier_vecs:
            if verbose:
                print("[Pipeline] Sem outliers disponíveis — ignorando adaptação.")
            return

        # ref_mean: média da camada mais semântica
        primary_layer = self.detector.layer_names[-1]
        gaussian = self.detector.gaussians[primary_layer]
        ref_mean = gaussian.mean

        # Vetores normais para o Fisher do EWC (domínio a preservar).
        # A camada primária é o último bloco do concat armazenado em
        # _train_features, logo corresponde aos últimos n_channels canais.
        normal_vecs = [
            gaussian._gap_project(f[:, -gaussian.n_channels:]).squeeze(0)
            for f in self._train_features[:50]
        ]

        self.finetuner.adapt(
            outlier_vecs=outlier_vecs,
            ref_mean=ref_mean,
            normal_vecs=normal_vecs,
            verbose=verbose,
        )

        # Re-fit PaDiM: combine stored train features with adapted outlier features
        # We don't have full outlier images, so we re-fit on original data only
        # (practical for edge — re-fitting on 224-image train set is fast with ResNet18)
        if self._train_features:
            self.finetuner.refit_padim(
                original_features=self._train_features,
                outlier_features=None,
                verbose=verbose,
            )

        # Reset drift window after adaptation
        self.detector.reset_window()
        if verbose:
            print("[Pipeline] Adaptation complete. Drift window reset.")

    # ──────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────

    def _extract_from_path(self, image_path: str) -> torch.Tensor:
        """Extrai features concatenadas. Retorna (1, C_total, H, W)."""
        img = Image.open(image_path).convert("RGB")
        x = self.transform(img).unsqueeze(0).to(self.device)
        return self.extractor.extract(x)

    def _extract_both(
        self, image_path: str
    ) -> tuple:
        """
        Extrai em uma única passagem forward:
          - features concatenadas (1, C_total, H, W)  → para PaDiM
          - features por camada  {layer: (1, C_l, H, W)} → para DriftDetector

        Reutiliza os hooks já registados: forward único, sem custo extra.
        """
        img = Image.open(image_path).convert("RGB")
        x = self.transform(img).unsqueeze(0).to(self.device)
        # extract_per_layer faz o forward e retorna dict
        per_layer = self.extractor.extract_per_layer(x)
        # concat é simplesmente torch.cat das camadas na dim de canal
        concat = torch.cat(list(per_layer.values()), dim=1)  # (1, C_total, H, W)
        return concat, per_layer

    @staticmethod
    def _collect_images(directory: str) -> List[str]:
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
        paths = []
        for root, _, files in os.walk(directory):
            for f in sorted(files):
                if Path(f).suffix.lower() in exts:
                    paths.append(os.path.join(root, f))
        return paths

    # ──────────────────────────────────────────
    # Save / Load
    # ──────────────────────────────────────────

    def save(self, model_dir: str):
        """Persist PaDiM model, drift detector, and adapter to disk."""
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        self.padim.save(os.path.join(model_dir, "padim.pt"))
        self.detector.save(os.path.join(model_dir, "detector.pt"))
        self.finetuner.save_adapter(os.path.join(model_dir, "adapter.pt"))
        print(f"[Pipeline] Saved all components → {model_dir}")

    def load(self, model_dir: str):
        padim_path = os.path.join(model_dir, "padim.pt")
        det_path = os.path.join(model_dir, "detector.pt")
        adapter_path = os.path.join(model_dir, "adapter.pt")

        if os.path.exists(padim_path):
            self.padim.load(padim_path)
        if os.path.exists(det_path):
            self.detector.load(det_path)
        if os.path.exists(adapter_path):
            self.finetuner.load_adapter(adapter_path)


# ──────────────────────────────────────────────
# Quick smoke-test
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import tempfile, shutil

    pipeline = InferencePipeline.build(
        backbone="resnet18",
        output_size=(28, 28),
        reduce_dim=50,
        device="cpu",
    )

    # Create dummy "training" images in a temp dir
    tmpdir = tempfile.mkdtemp()
    try:
        for i in range(10):
            img = Image.fromarray(
                torch.randint(0, 255, (224, 224, 3), dtype=torch.uint8).numpy()
            )
            img.save(os.path.join(tmpdir, f"train_{i:03d}.png"))

        pipeline.train(tmpdir, verbose=True)
        print("\n--- Inference ---")
        for i in range(5):
            img = Image.fromarray(
                torch.randint(0, 255, (224, 224, 3), dtype=torch.uint8).numpy()
            )
            path = os.path.join(tmpdir, f"test_{i}.png")
            img.save(path)
            result = pipeline.infer(path, verbose=True)
            print(result)
    finally:
        shutil.rmtree(tmpdir)
