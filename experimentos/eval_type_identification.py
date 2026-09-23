"""
eval_type_identification.py
---------------------------
Avalia, imagem a imagem, a identificacao da NATUREZA do drift pela camada
dominante do DriftDetector (metrica definida na metodologia, Secao 9.2):

  Regra:   camada dominante (distancia normalizada pelo p99 de referencia)
           == layer1  -> perturbacao FOTOMETRICA
           != layer1  -> perturbacao GEOMETRICA/ESTRUTURAL
  Verdade: rotation -> geometrica; demais 5 tipos -> fotometrica
           (combined contem componente rotacional atenuada, mas e
            classificado como fotometrico — ver metodologia, Secao 7).

Entradas (geradas por simulate_drift.py):
  - results/<cat>/drift_simulation_<cat>.csv        (MVTec, por imagem)
  - results/visa/<cat>/drift_simulation_<cat>.csv   (VisA, por imagem)
  - logs simulate_drift_<cat>.log ao lado de cada CSV (p99 de referencia
    por camada, parseados por analise_camadas.parse_log)

Saidas:
  - results/type_identification.csv          (benchmark x fase, agregado)
  - results/type_identification_detalhe.csv  (benchmark x categoria x fase)
  - resumo impresso, incluindo consistencia da camada dominante por
    combinacao categoria x drift na fase severa.

Uso:
    python experimentos/eval_type_identification.py
"""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from analise_camadas import read_log, parse_log, LAYERS

MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
    "wood", "zipper",
]
VISA_CATEGORIES = [
    "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
    "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
]
PHOTOMETRIC = {"illumination", "blur", "noise", "darkening", "combined"}
PHASES = ["drift_leve", "drift_medio", "drift_severo"]


def category_paths(benchmark: str, cat: str):
    base = Path("results") / ("visa" if benchmark == "visa" else "") / cat
    return (base / f"drift_simulation_{cat}.csv",
            base / f"simulate_drift_{cat}.log")


def eval_category(csv_path: Path, log_path: Path):
    """Retorna ({fase: [ok_foto, n_foto, ok_rot, n_rot]}, {(drift): Counter dominantes severo})."""
    ref, _ = parse_log(read_log(log_path))
    if set(ref) != set(LAYERS):
        raise ValueError(f"p99 de referencia incompleto em {log_path}: {ref}")

    per_phase = {ph: [0, 0, 0, 0] for ph in PHASES}
    dom_severo: dict = {}

    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            phase = row["phase"]
            if phase not in per_phase:
                continue
            ratios = [float(row[f"dist_{l}"]) / ref[l] for l in LAYERS]
            dominant = LAYERS[ratios.index(max(ratios))]
            pred_photo = dominant == "layer1"
            true_photo = row["drift_type"] in PHOTOMETRIC

            s = per_phase[phase]
            if true_photo:
                s[1] += 1
                s[0] += int(pred_photo)
            else:
                s[3] += 1
                s[2] += int(not pred_photo)

            if phase == "drift_severo":
                dom_severo.setdefault(row["drift_type"], Counter())[dominant] += 1

    return per_phase, dom_severo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_csv", default="results/type_identification.csv")
    ap.add_argument("--out_detail_csv",
                    default="results/type_identification_detalhe.csv")
    args = ap.parse_args()
    random.seed(42)

    benchmarks = [("mvtec", MVTEC_CATEGORIES), ("visa", VISA_CATEGORIES)]
    detail_rows, agg_rows = [], []

    for bench, cats in benchmarks:
        totals = {ph: [0, 0, 0, 0] for ph in PHASES}
        consist = []

        for cat in cats:
            csv_path, log_path = category_paths(bench, cat)
            if not csv_path.exists() or not log_path.exists():
                print(f"[eval_type] [skip] {bench}/{cat}: artefatos ausentes")
                continue
            per_phase, dom_severo = eval_category(csv_path, log_path)

            for ph in PHASES:
                ok_f, n_f, ok_r, n_r = per_phase[ph]
                for i in range(4):
                    totals[ph][i] += per_phase[ph][i]
                detail_rows.append({
                    "benchmark": bench, "categoria": cat, "fase": ph,
                    "acc_fotometrico": round(100 * ok_f / n_f, 1) if n_f else "",
                    "acc_rotation": round(100 * ok_r / n_r, 1) if n_r else "",
                    "acc_geral": round(100 * (ok_f + ok_r) / (n_f + n_r), 1),
                    "n_imgs": n_f + n_r,
                })
            for counter in dom_severo.values():
                consist.append(max(counter.values()) / sum(counter.values()))

        print(f"\n[eval_type] === {bench} ===")
        for ph in PHASES:
            ok_f, n_f, ok_r, n_r = totals[ph]
            acc_f = 100 * ok_f / n_f
            acc_r = 100 * ok_r / n_r
            acc_g = 100 * (ok_f + ok_r) / (n_f + n_r)
            print(f"  {ph:14s} fotometrico={acc_f:5.1f}%  "
                  f"rotation={acc_r:5.1f}%  geral={acc_g:5.1f}%  "
                  f"(n={n_f + n_r})")
            agg_rows.append({
                "benchmark": bench, "fase": ph,
                "acc_fotometrico": round(acc_f, 1),
                "acc_rotation": round(acc_r, 1),
                "acc_geral": round(acc_g, 1),
                "n_imgs": n_f + n_r,
            })
        print(f"  consistencia da dominante (severo): "
              f"media={100 * mean(consist):.1f}%  min={100 * min(consist):.1f}%  "
              f"({len(consist)} combinacoes)")

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        w.writeheader()
        w.writerows(agg_rows)
    print(f"\n[eval_type] [CSV] {out_csv}")

    out_detail = Path(args.out_detail_csv)
    with out_detail.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        w.writeheader()
        w.writerows(detail_rows)
    print(f"[eval_type] [CSV] {out_detail}")


if __name__ == "__main__":
    main()
