"""
eval_comparacao_homogenea.py
----------------------------
Reexecucao homogenea da comparacao proposto x baselines, usada na revisao
da dissertacao. Corrige cinco problemas do protocolo anterior
(baseline_driftlens.py / baseline_neural.py / baseline_traditional.py):

  1. Configuracao unica: o DriftDetector (proj_dim=32) e o PaDiM (56x56,
     448->100) sao construidos aqui, em vez de carregar checkpoints antigos
     (que misturavam proj_dim 16/32, janela 20/30 e PaDiM 28x28/56x56).
  2. Duas regras de decisao para o proposto, sobre o MESMO escore:
     janela 1 (decisao por imagem) e janela 20 (a mesma do DriftLens).
  3. Avaliacao fora da amostra: train/good e dividido (semente 42) em
     referencia (70%) e reserva (30%, minimo de `imgs_per_phase` imagens).
     Ajuste e calibracao usam so a referencia; o fluxo usa so a reserva.
  4. Sem repeticao dentro da janela: o fluxo percorre ciclicamente uma
     permutacao fixa da reserva, de modo que quaisquer `len(reserva)`
     imagens consecutivas tem imagens-base distintas. (Imagens repetidas
     encolhem a covariancia da janela e inflam FDD/MMD.)
  5. Aquecimento: antes de cada fluxo, `warmup` imagens normais (padrao
     100 = maior janela entre os detectores, KSWIN da river) passam por
     todos os detectores SEM serem contabilizadas, para que todo detector
     por janela ja esteja em regime na primeira imagem da fase normal.

Analises adicionais (fora do fluxo):
  - por imagem (janela 1): taxa de alarme na reserva, em test/good e em
    todas as imagens defeituosas de test/;
  - sonda de deslocamento natural: fracao de janelas de 20 imagens
    distintas de test/good sinalizadas por cada detector por janela
    (test/good foi adquirido separadamente de train/good).

Nao altera DriftDetector, PaDiMModel, FeatureExtractor nem os baselines:
reutiliza apply_drift (simulate_drift.py), MMDDetector/CUSUMFeatures/
DriftLensSimple (baseline_neural.py) e o DriftLens oficial de
third_party/drift-lens com a calibracao de baseline_driftlens.py.

Saidas (em --out_dir, padrao results/<categoria>):
  comparacao_homogenea.csv          drift_type x fase x detector (%)
  comparacao_homogenea_imagens.csv  uma linha por imagem contabilizada
  comparacao_homogenea_meta.csv     limiares, p99, alarmes por imagem, sonda

Uso:
  python experimentos/eval_comparacao_homogenea.py --category bottle
  python experimentos/eval_comparacao_homogenea.py --category candle \
      --data_root data/visa_mvtec --out_dir results/visa/candle \
      --save_dir checkpoints/visa/homogeneo/candle --no_classic
"""
import argparse
import csv
import random
import sys
import time
import warnings
from collections import deque
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

from padim_drift.feature_extractor import FeatureExtractor, get_transform
from padim_drift.drift_detector import DriftDetector
from padim_drift.padim_model import PaDiMModel
from simulate_drift import DriftStream, apply_drift
from baseline_neural import MMDDetector, CUSUMFeatures, DriftLensSimple, mmd2_unbiased

ROOT = Path(__file__).resolve().parents[1]
DRIFTLENS_SRC = ROOT / "third_party" / "drift-lens"
if not (DRIFTLENS_SRC / "driftlens" / "__init__.py").exists():
    raise RuntimeError(
        f"DriftLens nao encontrado em {DRIFTLENS_SRC}. "
        "Rode: git clone https://github.com/grecosalvatore/drift-lens "
        "third_party/drift-lens"
    )
sys.path.insert(0, str(DRIFTLENS_SRC))
from driftlens.driftlens import DriftLens

warnings.filterwarnings("ignore", category=np.exceptions.ComplexWarning)

EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
DRIFT_TYPES = ["illumination", "blur", "noise", "rotation", "darkening", "combined"]
CLASSIC = ["PageHinkley", "ADWIN", "KSWIN"]
SIGNALS = ["pixel", "anom"]
N_PROBE = 50


def list_images(directory: Path) -> List[Path]:
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in EXTS)


def defect_images(category_dir: Path) -> List[Path]:
    paths: List[Path] = []
    for sub in sorted((category_dir / "test").iterdir()):
        if sub.is_dir() and sub.name != "good":
            paths.extend(list_images(sub))
    return paths


class Features:
    """Uma passagem pela backbone -> mapas por camada agregados, embedding e,
    opcionalmente, o tensor concatenado (448 canais) para o PaDiM."""

    def __init__(self, extractor: FeatureExtractor, transform, device: str):
        self.extractor = extractor
        self.transform = transform
        self.device = device
        self.layers = extractor.cfg["layers"]

    @torch.no_grad()
    def __call__(self, pil_img: Image.Image, full: bool = False):
        x = self.transform(pil_img).unsqueeze(0).to(self.device)
        per_layer = self.extractor.extract_per_layer(x)
        # GAP de um mapa 1x1 e ele mesmo: o DriftDetector recebe o mapa ja
        # agregado e produz exatamente a mesma distancia que com o mapa cheio.
        pooled = {l: per_layer[l].mean(dim=[2, 3], keepdim=True) for l in self.layers}
        z = torch.cat([pooled[l].flatten() for l in self.layers]).cpu().numpy()
        concat = torch.cat([per_layer[l] for l in self.layers], dim=1) if full else None
        return pooled, z.astype(np.float64), concat


def calibrate_driftlens(E_ref: np.ndarray, window: int, n_pc: int, n_calib: int,
                        percentile: float):
    """Mesma calibracao de baseline_driftlens.py (rotulo unico, per-batch FDD)."""
    Y_ref = np.zeros(len(E_ref), dtype=np.int64)
    dl = DriftLens(label_list=[0])
    baseline = dl.estimate_baseline(E=E_ref, Y=Y_ref, label_list=[0],
                                    batch_n_pc=n_pc, per_label_n_pc=n_pc)
    dl.set_baseline(baseline)
    thr_obj = dl.random_sampling_threshold_estimation(
        label_list=[0], E=E_ref, Y=Y_ref, batch_n_pc=n_pc, per_label_n_pc=n_pc,
        window_size=window, n_samples=n_calib,
        distribution_distance_metric="frechet_drift_distance",
    )
    null_fdd = np.asarray(thr_obj[0], dtype=np.float64)
    return dl, float(np.percentile(null_fdd, percentile))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--data_root", default="data/mvtec_anomaly_detection")
    ap.add_argument("--out_dir", default=None, help="padrao: results/<categoria>")
    ap.add_argument("--save_dir", default=None,
                    help="padrao: checkpoints/homogeneo/<categoria>")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--feat_size", type=int, default=56)
    ap.add_argument("--proj_dim", type=int, default=32)
    ap.add_argument("--reduce_dim", type=int, default=100)
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--holdout", type=float, default=0.3)
    ap.add_argument("--imgs_per_phase", type=int, default=20)
    ap.add_argument("--n_calib", type=int, default=200)
    ap.add_argument("--percentile", type=float, default=99.0)
    ap.add_argument("--drift_types", nargs="+", default=DRIFT_TYPES)
    ap.add_argument("--no_classic", action="store_true",
                    help="nao roda PageHinkley/ADWIN/KSWIN (nem ajusta PaDiM)")
    ap.add_argument("--cuda", action="store_true")
    args = ap.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.time()

    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir or f"results/{args.category}")
    save_dir = Path(args.save_dir or f"checkpoints/homogeneo/{args.category}")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)
    cat_dir = Path(args.data_root) / args.category
    tag = f"[Homogeneo:{args.category}]"

    extractor = FeatureExtractor("resnet18", output_size=(args.feat_size, args.feat_size),
                                 device=device)
    feats = Features(extractor, get_transform(args.img_size), device)
    layer_channels = extractor.get_layer_channels()
    layers = list(layer_channels)

    # ── 0. Particao de train/good: referencia x reserva ──────
    train_all = list_images(cat_dir / "train" / "good")
    order = list(range(len(train_all)))
    random.Random(42).shuffle(order)
    n_hold = max(round(args.holdout * len(train_all)), args.imgs_per_phase)
    hold_paths = [train_all[i] for i in order[:n_hold]]
    ref_paths = [train_all[i] for i in order[n_hold:]]
    good_paths = list_images(cat_dir / "test" / "good")
    bad_paths = defect_images(cat_dir)
    print(f"{tag} referencia={len(ref_paths)}  reserva={len(hold_paths)}  "
          f"test/good={len(good_paths)}  test/defeitos={len(bad_paths)}")

    # ── 1. Referencia e calibracao (so a particao de referencia) ─
    need_padim = not args.no_classic
    ref_pooled, ref_z, ref_concat = [], [], []
    for p in ref_paths:
        pooled, z, concat = feats(Image.open(p).convert("RGB"), full=need_padim)
        ref_pooled.append(pooled)
        ref_z.append(z)
        if need_padim:
            ref_concat.append(concat)
    ref = np.stack(ref_z, axis=0)

    detectors: Dict[str, DriftDetector] = {}
    for name, w in (("w1", 1), ("wN", args.window)):
        det = DriftDetector(layer_channels=layer_channels, proj_dim=args.proj_dim,
                            window_size=w, percentile=args.percentile, device=device)
        det.build_reference(ref_pooled, verbose=False)
        detectors[name] = det
    det1, detN = detectors["w1"], detectors["wN"]
    assert det1.drift_threshold == detN.drift_threshold
    threshold = det1.drift_threshold
    p99 = {l: s["p99"] for l, s in det1.get_train_distance_stats().items()}
    det1.save(str(save_dir / "detector.pt"))
    print(f"{tag} limiar combinado={threshold:.4f}  p99="
          + ", ".join(f"{l}={p99[l]:.3f}" for l in layers))
    del ref_pooled

    padim = None
    if need_padim:
        padim = PaDiMModel(n_channels=sum(layer_channels.values()),
                           spatial_size=(args.feat_size, args.feat_size),
                           reduce_dim=args.reduce_dim, device=device)
        padim.fit(ref_concat, verbose=False)
        padim.save(str(save_dir / "padim.pt"))
        del ref_concat

    np.random.seed(42)
    mmd = MMDDetector(ref, window=args.window, n_calib=args.n_calib,
                      percentile=args.percentile)
    cusum = CUSUMFeatures(ref, percentile=args.percentile)
    dls = DriftLensSimple(ref, window=args.window, pca_dim=32, n_calib=args.n_calib,
                          percentile=args.percentile)
    np.random.seed(42)
    dl_off, dl_thr = calibrate_driftlens(ref.astype(np.float32), args.window, 32,
                                         args.n_calib, args.percentile)
    print(f"{tag} limiares: MMD={mmd.threshold:.4g}  CUSUM={cusum.threshold:.3f}  "
          f"DriftLens-simpl={dls.threshold:.4g}  DriftLens={dl_thr:.4g}")

    def fdd(E_w: np.ndarray) -> float:
        d = dl_off.compute_window_distribution_distances(
            E_w=E_w.astype(np.float32), Y_w=np.zeros(len(E_w), dtype=np.int64),
            distribution_distance_metric="frechet_drift_distance")
        return float(d["per-batch"])

    # ── 2. Alarme por imagem (W=1) em conjuntos completos ────
    def encode(paths: List[Path]):
        return [feats(Image.open(p).convert("RGB"))[:2] for p in paths]

    def per_image_alarm(encoded) -> float:
        fired = sum(int(det1.update(pooled).is_drift) for pooled, _ in encoded)
        det1.reset_window()
        return 100.0 * fired / max(len(encoded), 1)

    hold_enc = encode(hold_paths)
    good_enc = encode(good_paths)
    alarm = {
        "reserva": per_image_alarm(hold_enc),
        "test_good": per_image_alarm(good_enc),
        "defeitos": per_image_alarm(encode(bad_paths)),
    }
    print(f"{tag} W=1 alarme por imagem: reserva={alarm['reserva']:.1f}%  "
          f"test/good={alarm['test_good']:.1f}%  defeitos={alarm['defeitos']:.1f}%")

    # ── 3. Sonda de deslocamento natural: janelas de test/good ──
    probe = {"n_janelas": 0}
    if len(good_enc) >= args.window:
        rs = np.random.RandomState(42)
        hits = {"proposto_w20": 0, "DriftLens": 0, "MMD": 0, "DriftLens_simpl": 0}
        for _ in range(N_PROBE):
            idx = rs.choice(len(good_enc), args.window, replace=False)
            Z = np.stack([good_enc[i][1] for i in idx])
            detN.reset_window()
            r = None
            for i in idx:
                r = detN.update(good_enc[i][0])
            hits["proposto_w20"] += int(r.is_drift)
            hits["DriftLens"] += int(fdd(Z) > dl_thr)
            hits["MMD"] += int(mmd2_unbiased(mmd.reference, Z, mmd.sigma) > mmd.threshold)
            dls.reset()
            fired = False
            for z in Z:
                fired = dls.update(z)
            hits["DriftLens_simpl"] += int(fired)
        detN.reset_window()
        dls.reset()
        probe = {"n_janelas": N_PROBE,
                 **{k: round(100.0 * v / N_PROBE, 1) for k, v in hits.items()}}
        print(f"{tag} sonda test/good (janelas de {args.window}): "
              + "  ".join(f"{k}={v}%" for k, v in probe.items() if k != "n_janelas"))
    del hold_enc, good_enc

    # ── 4. Fluxo: aquecimento + 4 fases, por tipo de desvio ──
    if not args.no_classic:
        from river.drift import ADWIN, KSWIN, PageHinkley

        def make_classic():
            return {s: {"PageHinkley": PageHinkley(), "ADWIN": ADWIN(), "KSWIN": KSWIN()}
                    for s in SIGNALS}

    dl_window: deque = deque(maxlen=args.window)

    def step(pil_img: Image.Image, classic) -> dict:
        pooled, z, concat = feats(pil_img, full=classic is not None)
        r1 = det1.update(pooled)
        rN = detN.update(pooled)
        dl_window.append(z)
        fired_dl = len(dl_window) == args.window and fdd(np.stack(list(dl_window))) > dl_thr
        out = {
            "dist": r1.layer_distances,
            "combined": r1.combined_score,
            "proposto": r1.is_drift,
            "proposto_w20": rN.is_drift,
            "DriftLens": fired_dl,
            "MMD": mmd.update(z),
            "CUSUM": cusum.update(z),
            "DriftLens_simpl": dls.update(z),
        }
        if classic is not None:
            sig = {
                "pixel": float(np.asarray(pil_img.convert("L"), dtype=np.float32).mean()),
                "anom": float(padim.score(concat).max().item()),
            }
            for s in SIGNALS:
                for name, det in classic[s].items():
                    det.update(sig[s])
                    out[f"{name}_{s}"] = bool(det.drift_detected)
        return out

    det_cols = ["proposto", "DriftLens", "proposto_w20", "MMD", "CUSUM", "DriftLens_simpl"]
    if not args.no_classic:
        det_cols += [f"{d}_{s}" for d in CLASSIC for s in SIGNALS]
    phases = DriftStream.PHASES

    rows, img_rows = [], []
    for drift_type in args.drift_types:
        for det in (det1, detN):
            det.reset_window()
        mmd.reset(); cusum.reset(); dls.reset(); dl_window.clear()
        classic = make_classic() if not args.no_classic else None
        np.random.seed(42)

        # Percurso ciclico de uma permutacao fixa da reserva: quaisquer
        # len(reserva) imagens consecutivas tem imagens-base distintas.
        perm = list(hold_paths)
        random.Random(42).shuffle(perm)
        pos = 0

        def next_image() -> Image.Image:
            nonlocal pos
            img = Image.open(perm[pos % len(perm)]).convert("RGB")
            pos += 1
            return img

        for _ in range(args.warmup):
            step(next_image(), classic)

        counts = {ph: {c: 0 for c in ["N"] + det_cols} for ph, _ in phases}
        for phase_name, alpha in phases:
            for i in range(args.imgs_per_phase):
                out = step(apply_drift(next_image(), drift_type, alpha), classic)
                c = counts[phase_name]
                c["N"] += 1
                for col in det_cols:
                    c[col] += int(out[col])
                ratios = {l: out["dist"][l] / p99[l] for l in layers}
                img_rows.append({
                    "drift_type": drift_type, "fase": phase_name, "alpha": alpha, "idx": i,
                    **{f"d_{l}": round(out["dist"][l], 5) for l in layers},
                    "combinado": round(out["combined"], 5),
                    **{f"r_{l}": round(ratios[l], 5) for l in layers},
                    "dominante": max(ratios, key=ratios.get),
                    **{col: int(out[col]) for col in det_cols},
                })

        print(f"{tag} {drift_type:<12} " + "  ".join(
            f"{ph.replace('drift_', '')}: W1={100*counts[ph]['proposto']/counts[ph]['N']:.0f}"
            f"/W20={100*counts[ph]['proposto_w20']/counts[ph]['N']:.0f}"
            f"/DL={100*counts[ph]['DriftLens']/counts[ph]['N']:.0f}"
            for ph, _ in phases))
        for ph, _ in phases:
            n = counts[ph]["N"]
            rows.append({"drift_type": drift_type, "fase": ph, "N": n,
                         **{col: round(100.0 * counts[ph][col] / n, 1) for col in det_cols}})

    # ── 5. Saidas ────────────────────────────────────────────
    with open(out_dir / "comparacao_homogenea.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "comparacao_homogenea_imagens.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(img_rows[0].keys()))
        w.writeheader()
        w.writerows(img_rows)
    meta = {
        "categoria": args.category, "n_referencia": len(ref_paths),
        "n_reserva": len(hold_paths), "n_test_good": len(good_paths),
        "n_defeitos": len(bad_paths), "proj_dim": args.proj_dim, "window": args.window,
        "warmup": args.warmup, "limiar_combinado": round(threshold, 5),
        **{f"p99_{l}": round(p99[l], 5) for l in layers},
        "alarme_w1_reserva_pct": round(alarm["reserva"], 1),
        "alarme_w1_test_good_pct": round(alarm["test_good"], 1),
        "alarme_w1_defeitos_pct": round(alarm["defeitos"], 1),
        **{f"sonda_{k}": v for k, v in probe.items()},
        "limiar_MMD": mmd.threshold, "limiar_CUSUM": cusum.threshold,
        "limiar_DriftLens_simpl": dls.threshold, "limiar_DriftLens": dl_thr,
        "tempo_s": round(time.time() - t0, 1),
    }
    with open(out_dir / "comparacao_homogenea_meta.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta.keys()))
        w.writeheader()
        w.writerow(meta)
    print(f"{tag} CSVs em {out_dir}  ({meta['tempo_s']:.0f}s)")


if __name__ == "__main__":
    main()
