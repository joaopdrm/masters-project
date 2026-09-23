"""
drift_detector.py
-----------------
Detecção de concept drift label-free usando mapas de características
intermediárias da arquitetura PaDiM.

Fundamentação (Introdução do Mestrado):
  "Li et al. (2024) propõem o uso de mapas de características intermediárias,
   que capturam informações mais ricas e são sensíveis a mudanças sutis nos
   dados de entrada antes que a precisão final seja comprometida."

  "o mesmo mecanismo estatístico (Mahalanobis sobre mapas de features) pode
   ser reutilizado tanto para a detecção de anomalias quanto para a detecção
   de desvio de conceito, unificando os dois problemas sob uma mesma
   representação."

Design — monitoramento POR CAMADA (não colapso global):
  ┌─────────────┬────────────────┬──────────────────────────────────────┐
  │ Camada      │ Semântica      │ Tipo de drift detectado              │
  ├─────────────┼────────────────┼──────────────────────────────────────┤
  │ layer1 (L1) │ textura/bordas │ mudanças de iluminação, desgaste     │
  │ layer2 (L2) │ estrutura      │ variação de processo, deformação     │
  │ layer3 (L3) │ semântica alta │ mudança de categoria / objeto        │
  └─────────────┴────────────────┴──────────────────────────────────────┘

Por camada:
  1. GAP → vetor (C_l,)  [C_l = 64/128/256 para ResNet18]
  2. Projeção aleatória → dim 32 (condicionamento estável da covariância)
  3. Distribuição Gaussiana: μ_l, Σ_l^{-1}  (igual ao PaDiM, mas por imagem)
  4. Distância de Mahalanobis por camada a cada inferência

Score combinado = média ponderada das distâncias por camada.
Drift = janela deslizante do score combinado > limiar calibrado.
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch


# ──────────────────────────────────────────────
# Resultado por imagem
# ──────────────────────────────────────────────

@dataclass
class DriftResult:
    """Resultado completo da detecção de drift para uma imagem."""
    img_idx: int
    # Distância de Mahalanobis por camada
    layer_distances: Dict[str, float]
    # Score combinado (média ponderada)
    combined_score: float
    # Média da janela deslizante atual
    window_mean: float
    # Limiar calibrado
    threshold: float
    # Alarme de drift (janela completa + window_mean > threshold)
    is_drift: bool
    # Qual(is) camada(s) mais contribuíram
    drift_layers: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        layers_str = ", ".join(
            f"{l}={d:.3f}" for l, d in self.layer_distances.items()
        )
        flag = "DRIFT" if self.is_drift else "OK   "
        return (
            f"[{flag}] combined={self.combined_score:.3f} "
            f"(thr={self.threshold:.3f})  "
            f"window_mean={self.window_mean:.3f}  "
            f"layers=[{layers_str}]"
            + (f"  -> DRIFT em: {self.drift_layers}" if self.drift_layers else "")
        )


# ──────────────────────────────────────────────
# Distribuição Gaussiana por camada
# ──────────────────────────────────────────────

class LayerGaussian:
    """
    Distribuição Gaussiana multivariada para UMA camada.

    Fluxo: feature_map (1, C, H, W)
              -> GAP -> (C,)
              -> projeção aleatória -> (D,)
              -> Mahalanobis vs μ, Σ^{-1}
    """

    def __init__(
        self,
        n_channels: int,
        proj_dim: int = 32,
        reg_coeff: float = 0.01,
        device: str = "cpu",
        seed: int = 0,
    ):
        self.n_channels = n_channels
        self.proj_dim = min(proj_dim, n_channels)
        self.reg_coeff = reg_coeff
        self.device = device

        # Projeção aleatória fixa (mesma semente -> reprodutível)
        torch.manual_seed(seed)
        self.proj = torch.randn(n_channels, self.proj_dim, device=device)
        self.proj /= self.proj.norm(dim=0, keepdim=True).clamp(min=1e-8)

        self.mean: Optional[torch.Tensor] = None       # (D,)
        self.precision: Optional[torch.Tensor] = None  # (D, D)

    def fit(self, feature_maps: List[torch.Tensor]):
        """
        Ajusta a Gaussiana com base em feature maps de treino.
        Args:
            feature_maps: lista de (1, C, H, W) tensors.
        """
        vecs = [self._gap_project(fm) for fm in feature_maps]
        X = torch.cat(vecs, dim=0).to(self.device)   # (N, D)

        self.mean = X.mean(dim=0)                     # (D,)
        diff = X - self.mean                          # (N, D)
        cov = (diff.T @ diff) / X.shape[0]            # (D, D)
        eye = torch.eye(self.proj_dim, device=self.device)
        cov += self.reg_coeff * eye
        self.precision = torch.linalg.inv(cov)        # (D, D)

    def mahalanobis(self, feature_map: torch.Tensor) -> float:
        """Distância de Mahalanobis entre feature_map e a distribuição de treino."""
        vec = self._gap_project(feature_map)
        return self.mahalanobis_from_vector(vec)

    def mahalanobis_from_vector(self, vec: torch.Tensor) -> float:
        """Distância de Mahalanobis a partir de um vetor já projetado (1, D).

        Permite calcular a distância sobre um vetor transformado (ex.: pelo
        adapter do PartialFineTuner) sem refazer GAP + projeção aleatória.
        """
        assert self.mean is not None, "Chamar fit() antes de mahalanobis_from_vector()."
        vec = vec.to(self.device)                              # (1, D)
        diff = vec - self.mean                                 # (1, D)
        tmp = diff @ self.precision                            # (1, D)
        sq = (tmp * diff).sum().clamp(min=0)
        return float(sq.sqrt().item())

    def _gap_project(self, fm: torch.Tensor) -> torch.Tensor:
        """GAP -> (1, C) -> projeção -> (1, D)."""
        vec = fm.to(self.device).mean(dim=[2, 3])   # (B, C)
        return vec @ self.proj                       # (B, D)

    def state_dict(self) -> dict:
        return {
            "mean": self.mean.cpu() if self.mean is not None else None,
            "precision": self.precision.cpu() if self.precision is not None else None,
            "proj": self.proj.cpu(),
            "n_channels": self.n_channels,
            "proj_dim": self.proj_dim,
            "reg_coeff": self.reg_coeff,
        }

    def load_state_dict(self, d: dict):
        self.n_channels = d["n_channels"]
        self.proj_dim = d["proj_dim"]
        self.reg_coeff = d["reg_coeff"]
        self.proj = d["proj"].to(self.device)
        if d["mean"] is not None:
            self.mean = d["mean"].to(self.device)
            self.precision = d["precision"].to(self.device)


# ──────────────────────────────────────────────
# Detector principal — monitoramento por camada
# ──────────────────────────────────────────────

class DriftDetector:
    """
    Detecção de concept drift label-free via distância de Mahalanobis
    em mapas de características intermediárias (PaDiM-style).

    Cada camada da backbone tem sua própria Gaussiana de referência,
    permitindo identificar QUAL TIPO de drift ocorreu:
      - layer1 -> iluminação / textura superficial
      - layer2 -> estrutura / geometria
      - layer3 -> semântica / mudança de padrão profundo

    Args:
        layer_channels:  dict {nome_camada: n_canais}, ex: {"layer1": 64, ...}
        proj_dim:        dimensão da projeção aleatória por camada
        window_size:     tamanho da janela deslizante
        percentile:      percentil para calibração automática do limiar
        layer_weights:   pesos para score combinado (None = uniforme)
        drift_threshold: limiar manual (None = auto-calibrado)
        reg_coeff:       regularização da covariância
        device:          'cpu' ou 'cuda'
    """

    # Mapeamento semântico das camadas
    LAYER_SEMANTICS = {
        "layer1": "textura/iluminacao",
        "layer2": "estrutura/geometria",
        "layer3": "semantica/padrao",
        "features.3": "textura/iluminacao",
        "features.6": "estrutura/geometria",
        "features.13": "semantica/padrao",
    }

    def __init__(
        self,
        layer_channels: Dict[str, int],
        proj_dim: int = 32,
        window_size: int = 30,
        percentile: float = 99.0,
        layer_weights: Optional[Dict[str, float]] = None,
        drift_threshold: Optional[float] = None,
        reg_coeff: float = 0.01,
        device: str = "cpu",
    ):
        self.layer_channels = layer_channels
        self.layer_names = list(layer_channels.keys())
        self.proj_dim = proj_dim
        self.window_size = window_size
        self.percentile = percentile
        self.drift_threshold = drift_threshold
        self.reg_coeff = reg_coeff
        self.device = device

        # Pesos por camada (padrão: uniforme)
        if layer_weights is None:
            n = len(self.layer_names)
            self.layer_weights = {l: 1.0 / n for l in self.layer_names}
        else:
            self.layer_weights = layer_weights

        # Uma Gaussiana por camada
        self.gaussians: Dict[str, LayerGaussian] = {
            name: LayerGaussian(
                n_channels=ch,
                proj_dim=proj_dim,
                reg_coeff=reg_coeff,
                device=device,
            )
            for name, ch in layer_channels.items()
        }

        # Janela deslizante do score combinado
        self._window: deque = deque(maxlen=window_size)

        # Log completo de resultados
        self.log: List[DriftResult] = []
        self._img_counter: int = 0

        # Buffer de outliers: {layer: [(dist, vec), ...]}
        self.outlier_buffer: Dict[str, List[Tuple[float, torch.Tensor]]] = {
            l: [] for l in self.layer_names
        }
        self.outlier_buffer_max: int = 200

        # Distâncias de treino por camada (para análise)
        self._train_distances: Dict[str, List[float]] = {
            l: [] for l in self.layer_names
        }

    # ──────────────────────────────────────────
    # Construção da referência
    # ──────────────────────────────────────────

    def build_reference(
        self,
        per_layer_features: List[Dict[str, torch.Tensor]],
        verbose: bool = True,
    ):
        """
        Ajusta uma Gaussiana por camada com os dados de treino.

        Args:
            per_layer_features: lista de dicts {layer_name: (1, C, H, W)}
                                 — um dict por imagem de treino.
                                 Usar FeatureExtractor.extract_per_layer()
        """
        by_layer: Dict[str, List[torch.Tensor]] = {l: [] for l in self.layer_names}
        for feat_dict in per_layer_features:
            for layer_name in self.layer_names:
                by_layer[layer_name].append(feat_dict[layer_name])

        for layer_name in self.layer_names:
            self.gaussians[layer_name].fit(by_layer[layer_name])
            if verbose:
                sem = self.LAYER_SEMANTICS.get(layer_name, "")
                print(
                    f"  [DriftDetector] {layer_name} ({sem}): "
                    f"Gaussiana ajustada, N={len(by_layer[layer_name])}, "
                    f"D={self.proj_dim}"
                )

        # Calcular distâncias de treino para calibração automática
        for feat_dict in per_layer_features:
            for layer_name in self.layer_names:
                d = self.gaussians[layer_name].mahalanobis(feat_dict[layer_name])
                self._train_distances[layer_name].append(d)

        # Calibrar limiar no score combinado de treino
        if self.drift_threshold is None:
            combined_train = self._compute_combined(self._train_distances)
            self.drift_threshold = float(
                np.percentile(combined_train, self.percentile)
            )
            if verbose:
                print(
                    f"  [DriftDetector] Limiar auto-calibrado "
                    f"({self.percentile}º percentil do score combinado): "
                    f"{self.drift_threshold:.4f}"
                )

        if verbose:
            print(
                f"[DriftDetector] Referencia construida: "
                f"{len(per_layer_features)} imagens, "
                f"{len(self.layer_names)} camadas monitoradas."
            )

    # ──────────────────────────────────────────
    # Inferência online (1 imagem por vez)
    # ──────────────────────────────────────────

    def update(
        self,
        per_layer_feat: Dict[str, torch.Tensor],
        adapter: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        adapter_layer: Optional[str] = None,
    ) -> DriftResult:
        """
        Processa uma imagem e retorna o resultado de drift.

        Args:
            per_layer_feat: {layer_name: (1, C, H, W)}
                            Saída de FeatureExtractor.extract_per_layer()
            adapter:        função opcional (ex.: PartialFineTuner.apply_adapter)
                            aplicada ao vetor projetado de `adapter_layer` antes
                            do cálculo da distância de Mahalanobis dessa camada.
                            Sem efeito nas demais camadas.
            adapter_layer:  camada à qual `adapter` se aplica — normalmente a
                            mesma usada em get_top_outliers_combined() para
                            treinar o adapter (layer_names[-1]).

        Returns:
            DriftResult com distâncias por camada, score combinado, drift flag.
        """
        assert self.drift_threshold is not None, "Chamar build_reference() primeiro."

        # Distância de Mahalanobis por camada
        layer_dists: Dict[str, float] = {}
        for layer_name in self.layer_names:
            gaussian = self.gaussians[layer_name]
            vec = gaussian._gap_project(per_layer_feat[layer_name])
            if adapter is not None and layer_name == adapter_layer:
                vec = adapter(vec)
            d = gaussian.mahalanobis_from_vector(vec)
            layer_dists[layer_name] = d
            # Armazenar outlier se distância elevada
            if d > self.drift_threshold:
                self._store_outlier(layer_name, d, vec.squeeze(0).detach().cpu())

        # Score combinado (média ponderada)
        combined = sum(
            self.layer_weights[l] * layer_dists[l] for l in self.layer_names
        )

        # Janela deslizante
        self._window.append(combined)
        window_mean = float(np.mean(list(self._window)))

        # Alarme: janela completa E média > limiar
        is_drift = (
            len(self._window) == self.window_size
            and window_mean > self.drift_threshold
        )

        # Quais camadas disparam individualmente
        drift_layers = [
            f"{l} ({self.LAYER_SEMANTICS.get(l, '')})"
            for l in self.layer_names
            if layer_dists[l] > self.drift_threshold
        ]

        result = DriftResult(
            img_idx=self._img_counter,
            layer_distances=layer_dists,
            combined_score=combined,
            window_mean=window_mean,
            threshold=self.drift_threshold,
            is_drift=is_drift,
            drift_layers=drift_layers,
        )
        self.log.append(result)
        self._img_counter += 1
        return result

    # ──────────────────────────────────────────
    # Acesso aos outliers
    # ──────────────────────────────────────────

    def get_top_outliers_by_layer(
        self, layer_name: str, n: int = 20
    ) -> List[torch.Tensor]:
        """Top-n vetores com maior distância para uma camada específica."""
        buf = sorted(
            self.outlier_buffer[layer_name], key=lambda x: x[0], reverse=True
        )
        return [item[1] for item in buf[:n]]

    def get_top_outliers_combined(self, n: int = 20) -> List[torch.Tensor]:
        """Top-n outliers da camada mais semântica (layer3/features.13)."""
        primary = self.layer_names[-1]
        return self.get_top_outliers_by_layer(primary, n)

    def get_train_distance_stats(self) -> Dict[str, Dict[str, float]]:
        """Estatísticas das distâncias de treino por camada."""
        stats = {}
        for l in self.layer_names:
            d = np.array(self._train_distances[l])
            if len(d) == 0:
                continue
            stats[l] = {
                "mean": float(d.mean()),
                "std": float(d.std()),
                "p95": float(np.percentile(d, 95)),
                "p99": float(np.percentile(d, 99)),
                "max": float(d.max()),
            }
        return stats

    def reset_window(self):
        """Limpar janela após adaptação."""
        self._window.clear()

    def reset_outlier_buffer(self):
        for l in self.layer_names:
            self.outlier_buffer[l].clear()

    # ──────────────────────────────────────────
    # Métricas de análise do log
    # ──────────────────────────────────────────

    def summary(self) -> str:
        if not self.log:
            return "[DriftDetector] Nenhuma imagem processada."
        n = len(self.log)
        n_drift = sum(r.is_drift for r in self.log)
        mean_combined = np.mean([r.combined_score for r in self.log])
        lines = [
            f"[DriftDetector] Resumo: {n} imagens processadas",
            f"  Eventos de drift: {n_drift} ({100*n_drift/n:.1f}%)",
            f"  Score combinado médio: {mean_combined:.4f}",
            f"  Limiar: {self.drift_threshold:.4f}",
            f"  Distâncias de treino por camada:",
        ]
        for l, stats in self.get_train_distance_stats().items():
            sem = self.LAYER_SEMANTICS.get(l, "")
            lines.append(
                f"    {l} ({sem}): "
                f"média={stats['mean']:.3f}  "
                f"std={stats['std']:.3f}  "
                f"p99={stats['p99']:.3f}"
            )
        return "\n".join(lines)

    # ──────────────────────────────────────────
    # Internos
    # ──────────────────────────────────────────

    def _compute_combined(self, layer_dist_lists: Dict[str, List[float]]) -> List[float]:
        n = len(next(iter(layer_dist_lists.values())))
        return [
            sum(self.layer_weights[l] * layer_dist_lists[l][i] for l in self.layer_names)
            for i in range(n)
        ]

    def _store_outlier(self, layer: str, dist: float, vec: torch.Tensor):
        buf = self.outlier_buffer[layer]
        if len(buf) < self.outlier_buffer_max:
            buf.append((dist, vec))
        else:
            min_idx = min(range(len(buf)), key=lambda i: buf[i][0])
            if dist > buf[min_idx][0]:
                buf[min_idx] = (dist, vec)

    # ──────────────────────────────────────────
    # Persistência
    # ──────────────────────────────────────────

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "gaussians": {l: g.state_dict() for l, g in self.gaussians.items()},
            "drift_threshold": self.drift_threshold,
            "layer_channels": self.layer_channels,
            "layer_weights": self.layer_weights,
            "proj_dim": self.proj_dim,
            "window_size": self.window_size,
            "percentile": self.percentile,
            "reg_coeff": self.reg_coeff,
            "train_distances": self._train_distances,
        }, path)
        print(f"[DriftDetector] Salvo -> {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.drift_threshold = ckpt["drift_threshold"]
        self.layer_channels = ckpt["layer_channels"]
        self.layer_names = list(self.layer_channels.keys())
        self.layer_weights = ckpt["layer_weights"]
        self.proj_dim = ckpt["proj_dim"]
        self.window_size = ckpt["window_size"]
        self.percentile = ckpt["percentile"]
        self.reg_coeff = ckpt["reg_coeff"]
        self._train_distances = ckpt.get(
            "train_distances", {l: [] for l in self.layer_names}
        )
        self._window = deque(maxlen=self.window_size)
        for l, g in self.gaussians.items():
            if l in ckpt["gaussians"]:
                g.load_state_dict(ckpt["gaussians"][l])
        print(f"[DriftDetector] Carregado <- {path}")
