"""
eval_semantic_drift.py
----------------------
Teste da hipotese layer3 -> drift SEMANTICO: alimenta o DriftDetector
treinado em uma categoria-base com imagens NORMAIS de outra categoria
(mudanca real de objeto/produto) e verifica qual camada domina.

Protocolo:
  - Para cada par (base, alvo): carrega checkpoints/<base>/detector.pt,
    amostra n imagens de <alvo>/train/good (seed 42) e, por imagem,
    calcula a distancia de Mahalanobis por camada e a razao normalizada
    r_l = d_l / p99_l (p99 da propria base, restaurado do checkpoint).
  - Camada dominante por imagem = argmax r_l. A hipotese preve dominancia
    de layer3 (semantica/padrao) quando o objeto muda.

Saida: results/semantic_drift.csv + resumo agregado no stdout.

Uso:
    python experimentos/eval_semantic_drift.py
    python experimentos/eval_semantic_drift.py --bases bottle carpet --n_imgs 10
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

from padim_drift.feature_extractor import FeatureExtractor, get_transform
from padim_drift.drift_detector import DriftDetector

# Bases treinadas com feat_size=56 (mesma configuracao do protocolo principal)
BASES_DEFAULT = ["bottle", "carpet", "transistor", "hazelnut"]
MVTEC_ALL = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
    "wood", "zipper",
]


def collect_images(directory: Path, n: int):
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    paths = [p for p in sorted(directory.iterdir()) if p.suffix.lower() in exts]
    random.seed(42)
    return random.sample(paths, min(n, len(paths)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", nargs="+", default=BASES_DEFAULT)
    ap.add_argument("--targets", nargs="+", default=None,
                    help="Padrao: todas as demais categorias MVTec")
    ap.add_argument("--data_root", default="data/mvtec_anomaly_detection")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--feat_size", type=int, default=56)
    ap.add_argument("--n_imgs", type=int, default=20)
    ap.add_argument("--out_csv", default="results/semantic_drift.csv")
    ap.add_argument("--ckpt_root", default="checkpoints",
                    help="diretorio com <base>/detector.pt (ex.: checkpoints/homogeneo)")
    args = ap.parse_args()
    random.seed(42)
    torch.manual_seed(42)

    extractor = FeatureExtractor(
        "resnet18", output_size=(args.feat_size, args.feat_size), device="cpu")
    transform = get_transform(args.img_size)

    rows = []
    totals = {"layer1": 0, "layer2": 0, "layer3": 0, "n": 0}

    for base in args.bases:
        detector = DriftDetector(
            layer_channels=extractor.get_layer_channels(), device="cpu")
        detector.load(str(Path(args.ckpt_root) / base / "detector.pt"))
        layers = detector.layer_names
        p99 = {l: float(np.percentile(detector._train_distances[l], 99.0))
               for l in layers}
        print(f"\n[base={base}] p99: " +
              "  ".join(f"{l}={p99[l]:.3f}" for l in layers))

        targets = args.targets or [c for c in MVTEC_ALL if c != base]
        for target in targets:
            tdir = Path(args.data_root) / target / "train" / "good"
            if not tdir.is_dir():
                print(f"  [skip] {target}: sem {tdir}")
                continue

            dom = {l: 0 for l in layers}
            ratios_sum = {l: 0.0 for l in layers}
            alarms = 0
            paths = collect_images(tdir, args.n_imgs)
            for p in paths:
                x = transform(Image.open(p).convert("RGB")).unsqueeze(0)
                per_layer = extractor.extract_per_layer(x)
                r = {l: detector.gaussians[l].mahalanobis(per_layer[l]) / p99[l]
                     for l in layers}
                dominant = max(r, key=r.get)
                dom[dominant] += 1
                for l in layers:
                    ratios_sum[l] += r[l]
                # alarme por imagem: distancia combinada acima do limiar
                combined = sum(detector.layer_weights[l] *
                               r[l] * p99[l] for l in layers)
                alarms += int(combined > detector.drift_threshold)

            n = len(paths)
            for l in layers:
                totals[l] += dom[l]
            totals["n"] += n
            row = {
                "base": base, "target": target, "n": n,
                "alarme_pct": round(100 * alarms / n, 1),
                **{f"dom_{l}": dom[l] for l in layers},
                **{f"ratio_{l}": round(ratios_sum[l] / n, 3) for l in layers},
            }
            rows.append(row)
            print(f"  {target:12s} alarme={row['alarme_pct']:5.1f}%  "
                  f"dom l1/l2/l3 = {dom['layer1']:2d}/{dom['layer2']:2d}/{dom['layer3']:2d}  "
                  f"r-medio = {row['ratio_layer1']:.2f}/{row['ratio_layer2']:.2f}/{row['ratio_layer3']:.2f}")

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n = totals["n"]
    print(f"\n{'='*60}\n[Resumo] drift semantico cruzado — {n} imagens, "
          f"{len(rows)} pares base×alvo")
    for l in ("layer1", "layer2", "layer3"):
        print(f"  dominante {l}: {totals[l]:4d} ({100*totals[l]/n:.1f}%)")
    print(f"[CSV] {out}")


if __name__ == "__main__":
    main()
