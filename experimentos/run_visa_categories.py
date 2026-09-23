"""
run_visa_categories.py
----------------------
Roda a bateria de deteccao de drift nas categorias do VisA (convertidas para
layout MVTec por prepare_visa.py), reutilizando os scripts existentes sem
modificar a logica dos detectores — mesmo protocolo das categorias MVTec.

Para cada categoria:
  1. Constroi e salva o DriftDetector (referencia + limiar p99)
     -> checkpoints/visa/<cat>/detector.pt
     (PaDiM NAO e treinado: os testes de drift nao o utilizam)
  2. Roda simulate_drift.py       -> results/visa/<cat>/drift_simulation_<cat>.csv + log
  3. Roda baseline_driftlens.py   -> results/visa/<cat>/baseline_driftlens.csv + log

Ao final imprime a tabela agregada proposto vs DriftLens por categoria.

Uso:
    python experimentos/run_visa_categories.py
    python experimentos/run_visa_categories.py --categories candle pcb1
"""
import argparse
import csv
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import List

import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
DATA_ROOT_DEFAULT = "data/visa_mvtec"

VISA_CATEGORIES = [
    "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
    "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
]


def run(cmd: List[str], log_path: Path) -> int:
    print(f"\n$ {' '.join(cmd)}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.Popen(
            cmd, cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        for line in p.stdout:
            if "ComplexWarning" in line:
                continue
            sys.stdout.write(line)
            f.write(line)
        p.wait()
        return p.returncode


def build_detector(category: str, data_root: str, ckpt_dir: Path,
                   img_size: int = 224, feat_size: int = 56, proj_dim: int = 32):
    """Constroi apenas o DriftDetector (sem PaDiM) e salva detector.pt."""
    from padim_drift.feature_extractor import FeatureExtractor, get_transform
    from padim_drift.drift_detector import DriftDetector

    det_path = ckpt_dir / "detector.pt"
    if det_path.exists():
        print(f"  [skip] detector ja existe: {det_path}")
        return

    train_dir = Path(data_root) / category / "train" / "good"
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    paths = [p for p in sorted(train_dir.iterdir()) if p.suffix.lower() in exts]
    assert paths, f"Sem imagens em {train_dir}"

    extractor = FeatureExtractor("resnet18", output_size=(feat_size, feat_size), device="cpu")
    transform = get_transform(img_size)
    detector = DriftDetector(
        layer_channels=extractor.get_layer_channels(), proj_dim=proj_dim, device="cpu",
    )

    feats = []
    for p in paths:
        try:
            x = transform(Image.open(p).convert("RGB")).unsqueeze(0)
            feats.append(extractor.extract_per_layer(x))
        except Exception as e:
            print(f"  [WARN] {p.name}: {e}")
    detector.build_reference(feats, verbose=True)
    detector.save(str(det_path))


def aggregate(categories: List[str]):
    print(f"\n{'='*64}\nResumo VisA — media detection_rate (leve+medio+severo)\n{'='*64}")
    print(f"{'categoria':14s} {'proposto':>10s} {'DriftLens':>10s} {'FP prop.':>9s} {'FP DL':>7s}")
    for cat in categories:
        csv_path = ROOT / "results" / "visa" / cat / "baseline_driftlens.csv"
        if not csv_path.exists():
            print(f"{cat:14s} {'—':>10s} {'—':>10s}")
            continue
        with open(csv_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        drift_rows = [r for r in rows if r["fase"] != "normal"]
        normal_rows = [r for r in rows if r["fase"] == "normal"]
        mp = sum(float(r["proposto"]) for r in drift_rows) / max(len(drift_rows), 1)
        md = sum(float(r["DriftLens"]) for r in drift_rows) / max(len(drift_rows), 1)
        fp = sum(float(r["proposto"]) for r in normal_rows) / max(len(normal_rows), 1)
        fd = sum(float(r["DriftLens"]) for r in normal_rows) / max(len(normal_rows), 1)
        print(f"{cat:14s} {mp:9.1f}% {md:9.1f}% {fp:8.1f}% {fd:6.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=VISA_CATEGORIES)
    ap.add_argument("--data_root", default=DATA_ROOT_DEFAULT)
    ap.add_argument("--only_summary", action="store_true")
    args = ap.parse_args()
    random.seed(42)
    torch.manual_seed(42)

    if not args.only_summary:
        for cat in args.categories:
            print(f"\n{'='*64}\nCategoria VisA: {cat}\n{'='*64}")
            train_dir = Path(args.data_root) / cat / "train" / "good"
            if not train_dir.is_dir():
                print(f"  [skip] sem diretorio: {train_dir}")
                continue

            ckpt_dir = ROOT / "checkpoints" / "visa" / cat
            out_dir = ROOT / "results" / "visa" / cat
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            build_detector(cat, args.data_root, ckpt_dir)

            run([PY, "experimentos/simulate_drift.py",
                 "--category", cat,
                 "--data_root", args.data_root,
                 "--results_csv", str(out_dir / f"drift_simulation_{cat}.csv")],
                log_path=out_dir / f"simulate_drift_{cat}.log")

            run([PY, "experimentos/baseline_driftlens.py",
                 "--category", cat,
                 "--data_root", args.data_root,
                 "--load_dir", str(ckpt_dir),
                 "--out_csv", str(out_dir / "baseline_driftlens.csv")],
                log_path=out_dir / "baseline_driftlens.log")

    aggregate(args.categories)


if __name__ == "__main__":
    main()
