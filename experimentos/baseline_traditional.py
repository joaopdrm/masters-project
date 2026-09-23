"""
baseline_traditional.py
-----------------------
Compara o detector de drift por camadas intermediárias (proposto) com
baselines classicos da literatura usando implementacoes de TERCEIROS
(biblioteca `river`, https://github.com/online-ml/river), no MESMO stream.

Baselines (todos de `river.drift`, testados e mantidos pela comunidade):

  1. PageHinkley     -> Page (1954); revisado em Gama et al. (2014).
                       Estatistica cumulativa estilo CUSUM.
  2. ADWIN           -> Bifet & Gavalda (2007). Janela adaptativa.
  3. KSWIN           -> Raab, Heusinger & Schleif (2020). Janela + KS test.

Cada baseline e aplicado a dois sinais classicos da literatura
de drift (Gama 2014):
  - media de intensidade dos pixels  (monitoramento da ENTRADA)
  - anomaly score do PaDiM           (monitoramento da SAIDA do modelo)

Metrica:
  Para cada tipo de drift e cada fase (normal / leve / medio / severo):
    detection_rate = fracao de imagens da fase em que o detector dispara
                     ao menos uma vez ate aquele ponto da fase.

Saida: results/baseline_comparison.csv + print summary
"""
import argparse
import csv
import os
import random
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Baselines de terceiros (biblioteca river)
import river
from river.drift import PageHinkley, ADWIN, KSWIN

from padim_drift.feature_extractor import FeatureExtractor, get_transform
from padim_drift.drift_detector import DriftDetector
from padim_drift.padim_model import PaDiMModel
from simulate_drift import DriftStream


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def collect_train_paths(data_root: str, category: str) -> List[str]:
    train_dir = os.path.join(data_root, category, "train", "good")
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    return [os.path.join(train_dir, f)
            for f in sorted(os.listdir(train_dir))
            if Path(f).suffix.lower() in exts]


def pil_to_tensor(img: Image.Image, transform, device) -> torch.Tensor:
    return transform(img).unsqueeze(0).to(device)


def make_detectors():
    """
    Instancia os 3 detectores de drift da `river` com parametros padrao
    da biblioteca (defaults publicados pelos autores). Mantemos os defaults
    para nao haver suspeita de tuning a favor do metodo proposto.
    """
    return {
        "PageHinkley": PageHinkley(),
        "ADWIN":       ADWIN(),
        "KSWIN":       KSWIN(),
    }


def update_detector(det, x: float) -> bool:
    det.update(x)
    return bool(det.drift_detected)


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
    ap.add_argument("--drift_types", nargs="+",
                    default=["illumination", "blur", "noise", "rotation",
                             "darkening", "combined"])
    ap.add_argument("--out_csv", default="results/baseline_comparison.csv")
    args = ap.parse_args()

    device = "cpu"
    transform = get_transform(args.img_size)

    print(f"[lib] river=={river.__version__}  "
          f"(https://github.com/online-ml/river)")

    # ── 1. Carregar PaDiM + DriftDetector treinados ─────────
    # A resolucao espacial do extractor precisa bater com a do PaDiM
    # carregado (checkpoints antigos podem ter sido treinados com
    # --feat_size diferente do default, ex.: configuracao de edge 28x28).
    padim = PaDiMModel.from_file(os.path.join(args.load_dir, "padim.pt"),
                                 device=device)
    extractor = FeatureExtractor("resnet18",
                                 output_size=padim.spatial_size,
                                 device=device)
    detector = DriftDetector(layer_channels=extractor.get_layer_channels(),
                             device=device)
    detector.load(os.path.join(args.load_dir, "detector.pt"))

    train_paths = collect_train_paths(args.data_root, args.category)
    random.seed(42)

    # ── 2. Rodar detectores em paralelo no mesmo stream ─────
    # Sinais avaliados:
    #   - pixel : media de intensidade (entrada)
    #   - anom  : anomaly score PaDiM   (saida do modelo)
    # Detectores de river: PageHinkley, ADWIN, KSWIN
    signals  = ["pixel", "anom"]
    det_names = ["PageHinkley", "ADWIN", "KSWIN"]
    baseline_cols = [f"{d}_{s}" for d in det_names for s in signals]

    rows = []
    phases = [ph for ph, _ in DriftStream.PHASES]

    for drift_type in args.drift_types:
        stream = DriftStream(train_paths, drift_type,
                             imgs_per_phase=args.imgs_per_phase)

        # 1 instancia por (sinal, detector)
        baseline_dets = {sig: make_detectors() for sig in signals}
        detector.reset_window()

        counts = {ph_name: {"n": 0, "prop": 0,
                            **{col: 0 for col in baseline_cols}}
                  for ph_name in phases}

        for phase_name, alpha, pil_img in stream:
            x = pil_to_tensor(pil_img, transform, device)

            # proposto: drift por camadas intermediarias
            per_layer = extractor.extract_per_layer(x)
            r = detector.update(per_layer)

            # sinal 1: media de pixel (entrada)
            mean_pix = float(np.array(pil_img.convert("L"),
                                      dtype=np.float32).mean())
            # sinal 2: anomaly score PaDiM (saida)
            feats = extractor(x)
            score = float(padim.score(feats).max().item())

            sig_vals = {"pixel": mean_pix, "anom": score}

            c = counts[phase_name]
            c["n"]    += 1
            c["prop"] += int(r.is_drift)
            for d_name in det_names:
                for sig in signals:
                    det_obj = baseline_dets[sig][d_name]
                    fired = update_detector(det_obj, sig_vals[sig])
                    c[f"{d_name}_{sig}"] += int(fired)

        # print summary
        print(f"\n── {drift_type} ──")
        header = f"  {'fase':<14} {'N':>3}  {'proposto':>9}"
        for col in baseline_cols:
            header += f"  {col:>16}"
        print(header)
        for ph_name in phases:
            c = counts[ph_name]
            n = c["n"]
            line = f"  {ph_name:<14} {n:>3}  {100*c['prop']/n:>8.0f}%"
            for col in baseline_cols:
                line += f"  {100*c[col]/n:>15.0f}%"
            print(line)
            row = {
                "drift_type": drift_type,
                "phase": ph_name,
                "n": n,
                "proposed_layers_pct": round(100*c["prop"]/n, 1),
            }
            for col in baseline_cols:
                row[col + "_pct"] = round(100*c[col]/n, 1)
            rows.append(row)

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[CSV] {args.out_csv}")
    print(f"[ref] baselines: river=={river.__version__} "
          f"(PageHinkley, ADWIN, KSWIN com parametros default)")


if __name__ == "__main__":
    main()
