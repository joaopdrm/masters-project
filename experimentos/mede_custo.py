"""
Custo computacional por imagem, em CPU, dos dois ramos do sistema.

Mede, para as imagens da reserva de uma categoria (mesma particao 70/30 de
eval_comparacao_homogenea.py), o tempo de cada etapa da inferencia:

  1. pre-processamento (leitura da imagem, redimensionamento, normalizacao);
  2. extracao de caracteristicas (uma passagem pela ResNet-18 ate a layer3);
  3. ramo de anomalia (PaDiM: Mahalanobis por posicao e maximo do mapa);
  4. ramo de desvio (GAP, projecao, Mahalanobis por camada, razao pelo
     percentil 99 e camada dominante).

Tambem registra a memoria ocupada pelas estatisticas ajustadas de cada ramo.
Usa os modelos salvos por eval_comparacao_homogenea.py em
checkpoints/homogeneo/<categoria>.

Uso (a partir da raiz do repositorio):
    python experimentos/mede_custo.py --category bottle
"""
import argparse
import csv
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile

from padim_drift.drift_detector import DriftDetector
from padim_drift.feature_extractor import FeatureExtractor, get_transform
from padim_drift.padim_model import PaDiMModel

ImageFile.LOAD_TRUNCATED_IMAGES = True
EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def list_images(directory: Path):
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in EXTS)


def ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def bytes_of(*tensors) -> int:
    return sum(t.numel() * t.element_size() for t in tensors if t is not None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--data_root", default="data/mvtec_anomaly_detection")
    ap.add_argument("--load_dir", default=None, help="padrao: checkpoints/homogeneo/<categoria>")
    ap.add_argument("--out_csv", default="results/custo_computacional.csv")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--feat_size", type=int, default=56)
    ap.add_argument("--proj_dim", type=int, default=32)
    ap.add_argument("--holdout", type=float, default=0.3)
    ap.add_argument("--imgs_per_phase", type=int, default=20)
    ap.add_argument("--passes", type=int, default=3, help="passagens pela reserva")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--cuda", action="store_true")
    args = ap.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    load_dir = Path(args.load_dir or f"checkpoints/homogeneo/{args.category}")
    tag = f"[Custo:{args.category}]"

    # mesma particao de eval_comparacao_homogenea.py
    train_all = list_images(Path(args.data_root) / args.category / "train" / "good")
    order = list(range(len(train_all)))
    random.Random(42).shuffle(order)
    n_hold = max(round(args.holdout * len(train_all)), args.imgs_per_phase)
    hold_paths = [train_all[i] for i in order[:n_hold]]

    extractor = FeatureExtractor("resnet18", output_size=(args.feat_size, args.feat_size),
                                 device=device)
    transform = get_transform(args.img_size)
    layer_channels = extractor.get_layer_channels()
    layers = list(layer_channels)

    padim = PaDiMModel.from_file(str(load_dir / "padim.pt"), device=device)
    det = DriftDetector(layer_channels=layer_channels, proj_dim=args.proj_dim,
                        window_size=1, device=device)
    det.load(str(load_dir / "detector.pt"))
    p99 = {l: s["p99"] for l, s in det.get_train_distance_stats().items()}

    tempos = {"preprocessamento": [], "extracao": [], "ramo_anomalia": [], "ramo_desvio": []}
    sequencia = hold_paths * args.passes
    with torch.no_grad():
        for k, path in enumerate(sequencia[: args.warmup] + sequencia):
            medir = k >= args.warmup

            t0 = time.perf_counter()
            x = transform(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            t_pre = ms(t0)

            t0 = time.perf_counter()
            per_layer = extractor.extract_per_layer(x)
            t_ext = ms(t0)

            t0 = time.perf_counter()
            concat = torch.cat([per_layer[l] for l in layers], dim=1)
            escore = float(padim.score(concat).max())
            t_anom = ms(t0)

            t0 = time.perf_counter()
            razoes = {}
            for l in layers:
                g = det.gaussians[l]
                razoes[l] = g.mahalanobis_from_vector(g._gap_project(per_layer[l])) / p99[l]
            dominante = max(razoes, key=razoes.get)
            t_desv = ms(t0)

            if medir:
                tempos["preprocessamento"].append(t_pre)
                tempos["extracao"].append(t_ext)
                tempos["ramo_anomalia"].append(t_anom)
                tempos["ramo_desvio"].append(t_desv)
    del escore, dominante

    mem_anomalia = bytes_of(padim.mean, padim.cov_inv, padim.proj_matrix)
    mem_desvio = sum(bytes_of(g.mean, g.precision, g.proj) for g in det.gaussians.values())

    linhas = []
    for etapa, vals in tempos.items():
        vals_ord = sorted(vals)
        p95 = vals_ord[int(round(0.95 * (len(vals_ord) - 1)))]
        linhas.append({"categoria": args.category, "etapa": etapa,
                       "mediana_ms": f"{statistics.median(vals):.3f}", "p95_ms": f"{p95:.3f}",
                       "n_medicoes": len(vals), "memoria_bytes": ""})
    linhas.append({"categoria": args.category, "etapa": "memoria_ramo_anomalia", "mediana_ms": "",
                   "p95_ms": "", "n_medicoes": "", "memoria_bytes": mem_anomalia})
    linhas.append({"categoria": args.category, "etapa": "memoria_ramo_desvio", "mediana_ms": "",
                   "p95_ms": "", "n_medicoes": "", "memoria_bytes": mem_desvio})

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    print(f"{tag} reserva={len(hold_paths)} imagens x {args.passes} passagens "
          f"(aquecimento {args.warmup}); threads={torch.get_num_threads()}; "
          f"cpu={platform.processor()}")
    for r in linhas:
        print(f"{tag} {r['etapa']:<24} mediana={r['mediana_ms']:>9} ms  p95={r['p95_ms']:>9} ms  "
              f"mem={r['memoria_bytes']}")
    print(f"{tag} CSV -> {out}")


if __name__ == "__main__":
    main()
