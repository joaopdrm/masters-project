"""
baseline_driftlens.py
---------------------
Baseline DriftLens OFICIAL (Greco et al., 2024) aplicado ao mesmo stream
do baseline_traditional.py / baseline_neural.py.

Uso o codigo-fonte oficial do paper, clonado em third_party/drift-lens/,
sem reimplementar nada. Repositorio:
    https://github.com/grecosalvatore/drift-lens

Como o pipeline aqui e nao-supervisionado (anomalia/drift sem rotulos
de classe), uso a configuracao single-label (label=0 para todas as
imagens). Isso e a forma natural de aplicar DriftLens em um cenario
sem classificador: o "per-label" colapsa no "per-batch" Frechet Drift
Distance, que e o nucleo do metodo segundo o paper.

Pipeline:
  1. Embeddings = GAP(layer1) || GAP(layer2) || GAP(layer3) da ResNet18
     (mesmas features usadas pelo metodo proposto e pelo baseline_neural).
  2. Calibracao (so referencia):
       baseline = dl.estimate_baseline(E_ref, Y=0, label_list=[0],
                                       batch_n_pc, per_label_n_pc)
       thr_distro = dl.random_sampling_threshold_estimation(...)
       threshold  = percentil 99 da distribuicao nula (mesma criterio do
                    metodo proposto)
  3. Inferencia: janela deslizante de tamanho window_size; a cada nova
     imagem, se a janela esta cheia, dl.compute_window_distribution_distances
     -> drift se per-batch FDD > threshold.

Saida: results/baseline_driftlens.csv + log
"""

import argparse
import csv
import os
import sys
import warnings
from collections import deque
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# A Frechet Distance via autovalores pode gerar parte imaginaria numericamente
# desprezivel; o codigo do DriftLens converte para float diretamente.
warnings.filterwarnings("ignore", category=np.exceptions.ComplexWarning)

# ── Carregar DriftLens oficial a partir do clone ─────────────
ROOT = Path(__file__).resolve().parents[1]
DRIFTLENS_SRC = ROOT / "third_party" / "drift-lens"
if not (DRIFTLENS_SRC / "driftlens" / "__init__.py").exists():
    raise RuntimeError(
        f"DriftLens nao encontrado em {DRIFTLENS_SRC}. "
        "Rode: git clone https://github.com/grecosalvatore/drift-lens "
        "third_party/drift-lens"
    )
sys.path.insert(0, str(DRIFTLENS_SRC))
import driftlens
from driftlens.driftlens import DriftLens

from padim_drift.feature_extractor import FeatureExtractor, get_transform
from padim_drift.drift_detector import DriftDetector
from simulate_drift import DriftStream


def collect_train_paths(data_root: str, category: str) -> List[str]:
    train_dir = os.path.join(data_root, category, "train", "good")
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    return [os.path.join(train_dir, f)
            for f in sorted(os.listdir(train_dir))
            if Path(f).suffix.lower() in exts]


def pil_to_tensor(img: Image.Image, transform, device) -> torch.Tensor:
    return transform(img).unsqueeze(0).to(device)


def embed(extractor: FeatureExtractor, x: torch.Tensor) -> np.ndarray:
    per_layer = extractor.extract_per_layer(x)
    vecs = []
    for name in extractor.cfg["layers"]:
        gap = per_layer[name].mean(dim=[2, 3]).squeeze(0).cpu().numpy()
        vecs.append(gap)
    return np.concatenate(vecs, axis=0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--data_root", default="data/mvtec_anomaly_detection")
    ap.add_argument("--load_dir",  default="checkpoints/bottle")
    ap.add_argument("--img_size",  type=int, default=224)
    ap.add_argument("--feat_size", type=int, default=56)
    ap.add_argument("--imgs_per_phase", type=int, default=20)
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--batch_n_pc", type=int, default=32,
                    help="numero de componentes principais para per-batch")
    ap.add_argument("--per_label_n_pc", type=int, default=32,
                    help="numero de componentes principais por label")
    ap.add_argument("--n_calib", type=int, default=200,
                    help="amostras para estimar threshold nulo")
    ap.add_argument("--percentile", type=float, default=99.0)
    ap.add_argument("--drift_types", nargs="+",
                    default=["illumination", "blur", "noise", "rotation",
                             "darkening", "combined"])
    ap.add_argument("--out_csv", default="results/baseline_driftlens.csv")
    args = ap.parse_args()

    device = "cpu"
    transform = get_transform(args.img_size)

    print(f"[lib] DriftLens OFICIAL "
          f"(github.com/grecosalvatore/drift-lens, commit local)")

    # ── 1. Extrator + detector proposto ─────────────────────
    extractor = FeatureExtractor("resnet18",
                                 output_size=(args.feat_size, args.feat_size),
                                 device=device)
    detector = DriftDetector(layer_channels=extractor.get_layer_channels(),
                             device=device)
    detector.load(os.path.join(args.load_dir, "detector.pt"))

    # ── 2. Embeddings de referencia ─────────────────────────
    train_paths = collect_train_paths(args.data_root, args.category)
    print(f"[ref] {len(train_paths)} imagens normais (categoria={args.category})")
    E_ref = np.stack(
        [embed(extractor, pil_to_tensor(Image.open(p).convert("RGB"),
                                        transform, device))
         for p in train_paths],
        axis=0,
    )
    Y_ref = np.zeros(len(E_ref), dtype=np.int64)
    label_list = [0]
    print(f"[ref] E_ref shape={E_ref.shape}")

    # ── 3. Calibracao DriftLens (so na referencia) ──────────
    dl = DriftLens(label_list=label_list)
    print("[calib] estimate_baseline ...")
    baseline = dl.estimate_baseline(
        E=E_ref, Y=Y_ref, label_list=label_list,
        batch_n_pc=args.batch_n_pc,
        per_label_n_pc=args.per_label_n_pc,
    )
    dl.set_baseline(baseline)

    print(f"[calib] random_sampling_threshold_estimation "
          f"(n_samples={args.n_calib}, window={args.window}) ...")
    thr_obj = dl.random_sampling_threshold_estimation(
        label_list=label_list,
        E=E_ref, Y=Y_ref,
        batch_n_pc=args.batch_n_pc,
        per_label_n_pc=args.per_label_n_pc,
        window_size=args.window,
        n_samples=args.n_calib,
        distribution_distance_metric="frechet_drift_distance",
    )
    null_fdd = np.asarray(thr_obj[0], dtype=np.float64)
    threshold = float(np.percentile(null_fdd, args.percentile))
    print(f"[calib] null FDD: mean={null_fdd.mean():.3f} "
          f"max={null_fdd.max():.3f}  threshold(p{args.percentile:.0f})="
          f"{threshold:.3f}")

    # ── 4. Stream + detectores ──────────────────────────────
    rows = []
    phases = [ph for ph, _ in DriftStream.PHASES]

    for drift_type in args.drift_types:
        stream = DriftStream(train_paths, drift_type,
                             imgs_per_phase=args.imgs_per_phase)
        window: deque = deque(maxlen=args.window)
        detector.reset_window()

        counts = {ph: {"n": 0, "prop": 0, "dl": 0} for ph in phases}

        for phase_name, alpha, pil_img in stream:
            x = pil_to_tensor(pil_img, transform, device)
            per_layer = extractor.extract_per_layer(x)

            # proposto
            r = detector.update(per_layer)

            # DriftLens
            vecs = []
            for name in extractor.cfg["layers"]:
                gap = per_layer[name].mean(dim=[2, 3]).squeeze(0).cpu().numpy()
                vecs.append(gap)
            z = np.concatenate(vecs, axis=0).astype(np.float32)
            window.append(z)

            fired_dl = False
            if len(window) == args.window:
                E_w = np.stack(list(window), axis=0)
                Y_w = np.zeros(args.window, dtype=np.int64)
                d = dl.compute_window_distribution_distances(
                    E_w=E_w, Y_w=Y_w,
                    distribution_distance_metric="frechet_drift_distance",
                )
                fdd = float(d["per-batch"])
                fired_dl = fdd > threshold

            c = counts[phase_name]
            c["n"]    += 1
            c["prop"] += int(r.is_drift)
            c["dl"]   += int(fired_dl)

        print(f"\n── {drift_type} ──")
        print(f"  {'fase':<14} {'N':>3}  {'proposto':>9}  {'DriftLens(oficial)':>18}")
        for ph in phases:
            c = counts[ph]; n = c["n"]
            print(f"  {ph:<14} {n:>3}  "
                  f"{100*c['prop']/n:>8.0f}%  "
                  f"{100*c['dl']/n:>17.0f}%")
            rows.append({
                "drift_type": drift_type,
                "fase": ph,
                "N": n,
                "proposto":   round(100*c["prop"]/n, 1),
                "DriftLens":  round(100*c["dl"]/n, 1),
            })

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[CSV] {args.out_csv}")
    print(f"[ref] DriftLens oficial (Greco et al., 2024) "
          f"+ commit local em third_party/drift-lens")


if __name__ == "__main__":
    main()
