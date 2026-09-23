"""
baseline_neural.py
------------------
Baselines de deteccao de concept drift que operam DIRETAMENTE sobre os
embeddings (features) das camadas intermediarias da ResNet18, no mesmo
protocolo do baseline_traditional.py.

Tres detectores:

  1. MMD (Maximum Mean Discrepancy, RBF kernel) entre referencia e
     janela atual de embeddings.
        Ref: Gretton et al. (2012), JMLR 13.
        Detector estilo "two-sample test" muito usado em drift
        de representacao (Rabanser et al. 2019, Failing Loudly).

  2. CUSUM sobre distancia Mahalanobis escalar entre embedding novo
     e media de referencia.
        CUSUM: Page (1954). Aplicado aqui como teste sequencial sobre
        d_t = ||z_t - mu_ref||_Mahalanobis.

  3. DriftLens (simplificado) — versao fiel ao paper:
        Greco, Zugarini & Aiolli, "DriftLens: Real-time Unsupervised
        Concept Drift Detection by Evaluating Per-Label Embedding
        Distributions" (ICDMW 2024).
        Como o pipeline aqui e nao-supervisionado (sem rotulos), usamos
        a variante por *janela* (batch): PCA na referencia, e por janela
        nova comparamos (mean, cov) via Frechet Distance (FID) e
        sinalizamos quando FD supera o percentil 99 calibrado em
        janelas da referencia.

Todos os limiares sao calibrados APENAS na referencia, sem usar dados
de drift (mesmo protocolo do metodo proposto: percentil 99).

Saida: results/baseline_neural.csv + results/baseline_neural.log
"""

import argparse
import csv
import os
import random
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.decomposition import PCA

ImageFile.LOAD_TRUNCATED_IMAGES = True

from padim_drift.feature_extractor import FeatureExtractor, get_transform
from padim_drift.drift_detector import DriftDetector
from simulate_drift import DriftStream


# ──────────────────────────────────────────────
# Embedding por imagem (GAP por camada, concatenado)
# ──────────────────────────────────────────────

def embed_image(extractor: FeatureExtractor,
                pil_img: Image.Image,
                transform,
                device: str) -> np.ndarray:
    """Retorna vetor (D,) = concat(GAP(layer1), GAP(layer2), GAP(layer3))."""
    x = transform(pil_img).unsqueeze(0).to(device)
    per_layer = extractor.extract_per_layer(x)
    vecs = []
    for name in extractor.cfg["layers"]:
        fm = per_layer[name]                      # (1, C, H, W)
        gap = fm.mean(dim=[2, 3]).squeeze(0)      # (C,)
        vecs.append(gap.cpu().numpy())
    return np.concatenate(vecs, axis=0)           # (D,)


def collect_train_paths(data_root: str, category: str) -> List[str]:
    train_dir = os.path.join(data_root, category, "train", "good")
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    return [os.path.join(train_dir, f)
            for f in sorted(os.listdir(train_dir))
            if Path(f).suffix.lower() in exts]


def pil_to_tensor(img: Image.Image, transform, device) -> torch.Tensor:
    return transform(img).unsqueeze(0).to(device)


# ──────────────────────────────────────────────
# 1) MMD (RBF kernel) — Gretton et al. 2012
# ──────────────────────────────────────────────

def median_heuristic_sigma(X: np.ndarray, max_n: int = 500) -> float:
    """Bandwidth via heuristica da mediana (Gretton 2012)."""
    n = min(len(X), max_n)
    idx = np.random.RandomState(0).choice(len(X), n, replace=False)
    Xs = X[idx]
    sq = np.sum(Xs**2, axis=1, keepdims=True)
    d2 = sq + sq.T - 2.0 * Xs @ Xs.T
    d2 = np.clip(d2, 0, None)
    triu = d2[np.triu_indices_from(d2, k=1)]
    med = np.median(triu)
    return float(np.sqrt(max(med, 1e-6) / 2.0))


def _rbf_kernel(A: np.ndarray, B: np.ndarray, sigma: float) -> np.ndarray:
    sq_a = np.sum(A**2, axis=1, keepdims=True)
    sq_b = np.sum(B**2, axis=1, keepdims=True).T
    d2 = sq_a + sq_b - 2.0 * A @ B.T
    d2 = np.clip(d2, 0, None)
    return np.exp(-d2 / (2.0 * sigma**2))


def mmd2_unbiased(X: np.ndarray, Y: np.ndarray, sigma: float) -> float:
    """MMD^2 unbiased (Gretton 2012, eq. 3)."""
    Kxx = _rbf_kernel(X, X, sigma)
    Kyy = _rbf_kernel(Y, Y, sigma)
    Kxy = _rbf_kernel(X, Y, sigma)
    n = len(X); m = len(Y)
    np.fill_diagonal(Kxx, 0.0); np.fill_diagonal(Kyy, 0.0)
    return float(Kxx.sum() / (n*(n-1)) +
                 Kyy.sum() / (m*(m-1)) -
                 2.0 * Kxy.mean())


class MMDDetector:
    """
    Two-sample test online via MMD com janela deslizante.

    Calibracao (so dados normais):
      Para B sub-amostras aleatorias de tamanho `window` extraidas da
      referencia, calcula MMD^2 contra a propria referencia.
      Limiar = percentil 99 dessa distribuicao nula.
    """
    def __init__(self, reference: np.ndarray, window: int = 20,
                 n_calib: int = 200, percentile: float = 99.0, seed: int = 0):
        self.reference = reference
        self.window_size = window
        self.sigma = median_heuristic_sigma(reference)
        rng = np.random.RandomState(seed)
        nulls = []
        for _ in range(n_calib):
            idx = rng.choice(len(reference), window, replace=False)
            sample = reference[idx]
            nulls.append(mmd2_unbiased(reference, sample, self.sigma))
        self.threshold = float(np.percentile(nulls, percentile))
        self.buffer: deque = deque(maxlen=window)

    def reset(self):
        self.buffer.clear()

    def update(self, z: np.ndarray) -> bool:
        self.buffer.append(z)
        if len(self.buffer) < self.window_size:
            return False
        Y = np.stack(list(self.buffer), axis=0)
        score = mmd2_unbiased(self.reference, Y, self.sigma)
        return bool(score > self.threshold)


# ──────────────────────────────────────────────
# 2) CUSUM sobre distancia Mahalanobis escalar
# ──────────────────────────────────────────────

class CUSUMFeatures:
    """
    CUSUM (Page, 1954) sobre o sinal escalar
        d_t = sqrt( (z_t - mu)^T S^-1 (z_t - mu) )
    onde (mu, S) sao media/covariancia da referencia (com regularizacao).

    Calibracao (so dados normais):
      Roda CUSUM sobre a propria referencia e usa o maior valor observado
      (estatistica nula) * fator de seguranca (percentil 99) como limiar.
    """
    def __init__(self, reference: np.ndarray,
                 reg: float = 1e-3, percentile: float = 99.0):
        self.mu = reference.mean(axis=0)
        diff = reference - self.mu
        cov = (diff.T @ diff) / len(reference)
        cov += reg * np.eye(cov.shape[0])
        self.precision = np.linalg.inv(cov)

        # distancias na referencia
        d_ref = np.array([self._mahalanobis(z) for z in reference])
        self.mean_d = float(d_ref.mean())
        self.std_d  = float(d_ref.std() + 1e-8)
        # drift = desvio significativo (z-score) acumulado
        self.delta = self.std_d * 0.5  # tolerancia

        # Calibrar threshold rodando CUSUM em sub-streams aleatorios da ref
        rng = np.random.RandomState(0)
        peaks = []
        n = len(d_ref)
        for _ in range(200):
            perm = rng.permutation(n)
            s_max, s = 0.0, 0.0
            for i in perm:
                s = max(0.0, s + (d_ref[i] - self.mean_d - self.delta))
                s_max = max(s_max, s)
            peaks.append(s_max)
        self.threshold = float(np.percentile(peaks, percentile))

        self.s = 0.0

    def reset(self):
        self.s = 0.0

    def _mahalanobis(self, z: np.ndarray) -> float:
        d = z - self.mu
        v = float(d @ self.precision @ d)
        return float(np.sqrt(max(v, 0.0)))

    def update(self, z: np.ndarray) -> bool:
        d = self._mahalanobis(z)
        self.s = max(0.0, self.s + (d - self.mean_d - self.delta))
        return bool(self.s > self.threshold)


# ──────────────────────────────────────────────
# 3) DriftLens (simplificado, fiel ao paper)
# ──────────────────────────────────────────────

def _frechet_distance(mu1, S1, mu2, S2) -> float:
    """FID entre N(mu1,S1) e N(mu2,S2). Versao estavel sem sqrtm exato."""
    diff = mu1 - mu2
    # tr( S1 + S2 - 2 (S1 S2)^{1/2} ) — aproximamos via autovalores de S1 S2
    prod = S1 @ S2
    # eigvals podem ter pequena parte imaginaria por ruido numerico
    ev = np.linalg.eigvals(prod)
    ev = np.real(ev)
    ev = np.clip(ev, 0.0, None)
    tr_sqrt = float(np.sqrt(ev).sum())
    fd = float(diff @ diff + np.trace(S1) + np.trace(S2) - 2.0 * tr_sqrt)
    return max(fd, 0.0)


class DriftLensSimple:
    """
    Versao nao-supervisionada (single-cluster) do DriftLens:
      - PCA(d=k) ajustada na referencia
      - distribuicao de referencia = N(mu_ref, S_ref) no espaco PCA
      - por janela de B embeddings novos: ajusta N(mu_b, S_b) e
        calcula Frechet Distance (FID) vs (mu_ref, S_ref)
      - drift quando FD > threshold (calibrado em janelas da ref)
    """
    def __init__(self, reference: np.ndarray, window: int = 20,
                 pca_dim: int = 32, n_calib: int = 200,
                 percentile: float = 99.0, seed: int = 0,
                 reg: float = 1e-4):
        pca_dim = min(pca_dim, reference.shape[1], len(reference) - 1)
        self.pca = PCA(n_components=pca_dim, random_state=seed)
        Z = self.pca.fit_transform(reference)
        self.mu_ref = Z.mean(axis=0)
        diff = Z - self.mu_ref
        self.S_ref = (diff.T @ diff) / len(Z) + reg * np.eye(pca_dim)
        self.reg = reg
        self.window_size = window

        # Calibrar threshold com sub-amostras de tamanho `window`
        rng = np.random.RandomState(seed)
        nulls = []
        for _ in range(n_calib):
            idx = rng.choice(len(Z), window, replace=False)
            B = Z[idx]
            mu_b = B.mean(axis=0)
            d = B - mu_b
            S_b = (d.T @ d) / window + reg * np.eye(pca_dim)
            nulls.append(_frechet_distance(self.mu_ref, self.S_ref, mu_b, S_b))
        self.threshold = float(np.percentile(nulls, percentile))

        self.buffer: deque = deque(maxlen=window)

    def reset(self):
        self.buffer.clear()

    def update(self, z: np.ndarray) -> bool:
        z_pca = self.pca.transform(z[None, :])[0]
        self.buffer.append(z_pca)
        if len(self.buffer) < self.window_size:
            return False
        B = np.stack(list(self.buffer), axis=0)
        mu_b = B.mean(axis=0)
        d = B - mu_b
        S_b = (d.T @ d) / self.window_size + self.reg * np.eye(B.shape[1])
        fd = _frechet_distance(self.mu_ref, self.S_ref, mu_b, S_b)
        return bool(fd > self.threshold)


# ──────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--data_root", default="data/mvtec_anomaly_detection")
    ap.add_argument("--load_dir",  default="checkpoints/bottle")
    ap.add_argument("--img_size",  type=int, default=224)
    ap.add_argument("--feat_size", type=int, default=56)
    ap.add_argument("--imgs_per_phase", type=int, default=20)
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--pca_dim", type=int, default=32)
    ap.add_argument("--n_ref",  type=int, default=0,
                    help="0 = usa todas as imagens normais de treino")
    ap.add_argument("--drift_types", nargs="+",
                    default=["illumination", "blur", "noise", "rotation",
                             "darkening", "combined"])
    ap.add_argument("--out_csv", default="results/baseline_neural.csv")
    args = ap.parse_args()

    device = "cpu"
    transform = get_transform(args.img_size)

    # ── 1. Carregar extrator + detector proposto ────────────
    extractor = FeatureExtractor("resnet18",
                                 output_size=(args.feat_size, args.feat_size),
                                 device=device)
    detector = DriftDetector(layer_channels=extractor.get_layer_channels(),
                             device=device)
    detector.load(os.path.join(args.load_dir, "detector.pt"))

    # ── 2. Construir referencia de embeddings ──────────────
    train_paths = collect_train_paths(args.data_root, args.category)
    if args.n_ref > 0:
        train_paths = train_paths[:args.n_ref]
    print(f"[ref] embeddings de {len(train_paths)} imagens normais "
          f"(GAP concat layer1+layer2+layer3, D={64+128+256}={64+128+256})")

    ref_embs = []
    for p in train_paths:
        img = Image.open(p).convert("RGB")
        ref_embs.append(embed_image(extractor, img, transform, device))
    ref_embs = np.stack(ref_embs, axis=0).astype(np.float64)
    print(f"[ref] shape={ref_embs.shape}")

    # ── 3. Instanciar baselines (calibracao SOH na ref) ────
    print("[calib] MMD ...")
    mmd = MMDDetector(ref_embs, window=args.window)
    print(f"        sigma={mmd.sigma:.3f}  threshold={mmd.threshold:.4g}")

    print("[calib] CUSUM (features) ...")
    cusum = CUSUMFeatures(ref_embs)
    print(f"        mean_d={cusum.mean_d:.3f}  delta={cusum.delta:.3f}  "
          f"threshold={cusum.threshold:.3f}")

    print("[calib] DriftLens (simplificado) ...")
    dl = DriftLensSimple(ref_embs, window=args.window, pca_dim=args.pca_dim)
    print(f"        pca_dim={dl.pca.n_components_}  "
          f"threshold={dl.threshold:.4g}")

    # ── 4. Rodar no stream simulado ─────────────────────────
    rows = []
    phases = [ph for ph, _ in DriftStream.PHASES]

    for drift_type in args.drift_types:
        stream = DriftStream(train_paths, drift_type,
                             imgs_per_phase=args.imgs_per_phase)
        mmd.reset(); cusum.reset(); dl.reset()
        detector.reset_window()

        counts = {ph: {"n": 0, "prop": 0, "mmd": 0,
                       "cusum": 0, "dlens": 0} for ph in phases}

        for phase_name, alpha, pil_img in stream:
            x = pil_to_tensor(pil_img, transform, device)
            per_layer = extractor.extract_per_layer(x)

            # proposto
            r = detector.update(per_layer)

            # embedding GAP concat
            vecs = []
            for name in extractor.cfg["layers"]:
                fm = per_layer[name]
                gap = fm.mean(dim=[2, 3]).squeeze(0).cpu().numpy()
                vecs.append(gap)
            z = np.concatenate(vecs, axis=0).astype(np.float64)

            fired_mmd   = mmd.update(z)
            fired_cusum = cusum.update(z)
            fired_dlens = dl.update(z)

            c = counts[phase_name]
            c["n"]     += 1
            c["prop"]  += int(r.is_drift)
            c["mmd"]   += int(fired_mmd)
            c["cusum"] += int(fired_cusum)
            c["dlens"] += int(fired_dlens)

        print(f"\n── {drift_type} ──")
        print(f"  {'fase':<14} {'N':>3}  {'proposto':>9}  "
              f"{'MMD':>6}  {'CUSUM_feat':>10}  {'DriftLens':>9}")
        for ph in phases:
            c = counts[ph]; n = c["n"]
            print(f"  {ph:<14} {n:>3}  "
                  f"{100*c['prop']/n:>8.0f}%  "
                  f"{100*c['mmd']/n:>5.0f}%  "
                  f"{100*c['cusum']/n:>9.0f}%  "
                  f"{100*c['dlens']/n:>8.0f}%")
            rows.append({
                "drift_type": drift_type,
                "fase": ph,
                "N": n,
                "proposto":         round(100*c["prop"]/n, 1),
                "MMD":              round(100*c["mmd"]/n, 1),
                "CUSUM_features":   round(100*c["cusum"]/n, 1),
                "DriftLens":        round(100*c["dlens"]/n, 1),
            })

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[CSV] {args.out_csv}")
    print("[ref] baselines: MMD (Gretton 2012), CUSUM (Page 1954),"
          " DriftLens simplificado (Greco et al. 2024)")


if __name__ == "__main__":
    main()
