"""
eval_adaptation_recovery.py
----------------------------
Avalia se o ajuste fino parcial (PartialFineTuner: adapter residual + EWC)
reduz o score de drift sob desvio sustentado, e se a capacidade de detectar
anomalias reais (defeitos) e preservada apos a adaptacao (sem esquecimento
catastrofico).

Protocolo:
  1. Carrega PaDiM + DriftDetector + Adapter ja treinados de checkpoints/<cat>/.
  2. Transmite um stream de imagens com drift severo (tipo especificado) via
     simulate_drift.DriftStream, aplicando o adapter na camada mais semantica
     a cada chamada de DriftDetector.update() (ver inference_pipeline.py).
  3. Ao acumular `--drift_events_to_adapt` eventos de drift, dispara:
       - sanity check PRE-adaptacao em defeitos reais + normais de teste
       - finetuner.adapt() + finetuner.refit_padim() + detector.reset_window()
       - sanity check POS-adaptacao nos MESMOS defeitos + normais
  4. Compara combined_score medio no stream sintetico ANTES vs DEPOIS da
     adaptacao, e compara o sanity check pre/pos para verificar se defeitos
     reais continuam pontuando acima dos normais apos a adaptacao.

Saida: results/<categoria>/adaptation_recovery.csv + resumo no stdout/log.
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

from padim_drift.feature_extractor import FeatureExtractor, get_transform
from padim_drift.drift_detector import DriftDetector
from padim_drift.padim_model import PaDiMModel
from padim_drift.trainer_finetune import PartialFineTuner
from simulate_drift import DriftStream


def collect_images(directory: str, limit: int = 0) -> List[str]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    paths = []
    if not os.path.isdir(directory):
        return paths
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            if Path(f).suffix.lower() in exts:
                paths.append(os.path.join(root, f))
    return paths[:limit] if limit > 0 else paths


def pil_to_tensor(img, transform, device):
    return transform(img).unsqueeze(0).to(device)


def score_image(pil_img, extractor, padim, detector, finetuner, primary_layer, transform, device):
    x = pil_to_tensor(pil_img, transform, device)
    per_layer = extractor.extract_per_layer(x)
    concat = torch.cat(list(per_layer.values()), dim=1)
    anomaly = float(padim.score(concat).max().item())
    result = detector.update(
        per_layer, adapter=finetuner.apply_adapter, adapter_layer=primary_layer,
    )
    return anomaly, result


def mean_or_nan(xs):
    return float(np.mean(xs)) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--data_root", default="data/mvtec_anomaly_detection")
    ap.add_argument("--load_dir", default=None)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--proj_dim", type=int, default=32)
    ap.add_argument("--window_size", type=int, default=30)
    ap.add_argument("--drift_type", default="illumination")
    ap.add_argument("--n_drift_imgs", type=int, default=60)
    ap.add_argument("--drift_events_to_adapt", type=int, default=5)
    ap.add_argument("--adapt_top_k", type=int, default=20)
    ap.add_argument("--n_sanity_imgs", type=int, default=15)
    ap.add_argument("--out_csv", default=None)
    args = ap.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    device = "cpu"

    load_dir = args.load_dir or f"checkpoints/{args.category}"
    out_csv = Path(args.out_csv or f"results/{args.category}/adaptation_recovery.csv")

    # ── Carregar PaDiM (define a resolucao espacial do extractor) ──────
    padim = PaDiMModel.from_file(os.path.join(load_dir, "padim.pt"), device=device)
    feat_size = padim.spatial_size[0]

    extractor = FeatureExtractor("resnet18", output_size=(feat_size, feat_size), device=device)
    transform = get_transform(args.img_size)

    detector = DriftDetector(
        layer_channels=extractor.get_layer_channels(),
        proj_dim=args.proj_dim, window_size=args.window_size, device=device,
    )
    detector.load(os.path.join(load_dir, "detector.pt"))

    finetuner = PartialFineTuner(
        feature_dim=detector.proj_dim, padim_model=padim, extractor=extractor, device=device,
    )
    adapter_path = os.path.join(load_dir, "adapter.pt")
    if os.path.exists(adapter_path):
        finetuner.load_adapter(adapter_path)

    primary_layer = detector.layer_names[-1]

    def score(pil_img):
        return score_image(pil_img, extractor, padim, detector, finetuner,
                            primary_layer, transform, device)

    print(f"[AdaptRecovery] categoria={args.category}  drift={args.drift_type}  "
          f"feat_size={feat_size}  primary_layer={primary_layer}")

    # ── Dados: treino (stream + refit), defeitos reais, normais de teste ──
    train_dir = os.path.join(args.data_root, args.category, "train", "good")
    train_paths = collect_images(train_dir)
    assert train_paths, f"Sem imagens em {train_dir}"

    train_feats = []
    for p in train_paths:
        try:
            x = pil_to_tensor(Image.open(p).convert("RGB"), transform, device)
            train_feats.append(extractor.extract(x))
        except Exception:
            continue

    test_dir = os.path.join(args.data_root, args.category, "test")
    defect_dirs = [
        d for d in (os.listdir(test_dir) if os.path.isdir(test_dir) else [])
        if d != "good" and os.path.isdir(os.path.join(test_dir, d))
    ]
    defect_paths = []
    for d in defect_dirs:
        defect_paths += collect_images(os.path.join(test_dir, d))
    random.shuffle(defect_paths)
    defect_paths = defect_paths[: args.n_sanity_imgs]

    normal_paths = collect_images(os.path.join(test_dir, "good"), limit=args.n_sanity_imgs)

    # ── Stream de drift severo (fase unica) ─────────────────────────
    stream = DriftStream(train_paths, drift_type=args.drift_type, imgs_per_phase=args.n_drift_imgs)
    severo_imgs = []
    for phase_name, _, pil_img in stream:
        if phase_name == "drift_severo":
            severo_imgs.append(pil_img)
        if len(severo_imgs) >= args.n_drift_imgs:
            break

    detector.reset_window()
    rows = []
    drift_event_count = 0
    adapt_idx = None
    sanity_pre, sanity_post = {}, {}

    for i, pil_img in enumerate(severo_imgs):
        anomaly, result = score(pil_img)
        rows.append({
            "idx": i,
            "phase": "pre_adapt" if adapt_idx is None else "post_adapt",
            "anomaly_score": anomaly,
            "combined_score": result.combined_score,
            "layer3_dist": result.layer_distances[primary_layer],
            "is_drift": result.is_drift,
        })
        if result.is_drift:
            drift_event_count += 1

        if adapt_idx is None and drift_event_count >= args.drift_events_to_adapt:
            print(f"\n[AdaptRecovery] {drift_event_count} eventos de drift acumulados "
                  f"na imagem {i} -- disparando adaptacao...")

            # Sanity check PRE-adaptacao (adapter ainda proximo da identidade)
            for label, paths in (("defect", defect_paths), ("normal", normal_paths)):
                combined, layer3 = [], []
                for p in paths:
                    try:
                        _, r = score(Image.open(p).convert("RGB"))
                        combined.append(r.combined_score)
                        layer3.append(r.layer_distances[primary_layer])
                    except Exception:
                        continue
                sanity_pre[label] = {"combined": combined, "layer3": layer3}

            outliers = detector.get_top_outliers_combined(n=args.adapt_top_k)
            gaussian = detector.gaussians[primary_layer]
            ref_mean = gaussian.mean
            # Fisher do EWC sobre vetores NORMAIS (dominio a preservar);
            # a camada primaria e o ultimo bloco do concat de treino.
            normal_vecs = [
                gaussian._gap_project(f[:, -gaussian.n_channels:]).squeeze(0)
                for f in train_feats[:50]
            ]
            finetuner.adapt(outliers, ref_mean, normal_vecs=normal_vecs, verbose=True)
            finetuner.refit_padim(original_features=train_feats, verbose=True)
            detector.reset_window()
            adapt_idx = i

            # Sanity check POS-adaptacao (mesmas imagens, adapter treinado)
            for label, paths in (("defect", defect_paths), ("normal", normal_paths)):
                combined, layer3 = [], []
                for p in paths:
                    try:
                        _, r = score(Image.open(p).convert("RGB"))
                        combined.append(r.combined_score)
                        layer3.append(r.layer_distances[primary_layer])
                    except Exception:
                        continue
                sanity_post[label] = {"combined": combined, "layer3": layer3}

            detector.reset_window()

    # ── Resumo ───────────────────────────────────────────────────────
    pre = [r["combined_score"] for r in rows if r["phase"] == "pre_adapt"]
    post = [r["combined_score"] for r in rows if r["phase"] == "post_adapt"]
    pre_l3 = [r["layer3_dist"] for r in rows if r["phase"] == "pre_adapt"]
    post_l3 = [r["layer3_dist"] for r in rows if r["phase"] == "post_adapt"]

    print(f"\n{'='*70}\n[Resumo] {args.category} / {args.drift_type}  "
          f"adaptacao disparada em idx={adapt_idx}\n{'='*70}")

    if adapt_idx is not None and post:
        print(f"Stream sintetico (drift_severo, mesma condicao antes/depois):")
        print(f"  combined_score  pre-adapt: media={np.mean(pre):.4f}  "
              f"pos-adapt: media={np.mean(post):.4f}  "
              f"delta={np.mean(post)-np.mean(pre):+.4f}")
        print(f"  layer3_dist     pre-adapt: media={np.mean(pre_l3):.4f}  "
              f"pos-adapt: media={np.mean(post_l3):.4f}  "
              f"delta={np.mean(post_l3)-np.mean(pre_l3):+.4f}")

        print(f"\nSanity check (mesmas imagens, pre vs pos adaptacao):")
        for label in ("defect", "normal"):
            pc = mean_or_nan(sanity_pre[label]["combined"])
            po = mean_or_nan(sanity_post[label]["combined"])
            print(f"  [{label:6s}] combined_score  pre={pc:.4f}  pos={po:.4f}  "
                  f"delta={po-pc:+.4f}")
    else:
        print(f"  [WARN] Adaptacao NAO disparou dentro do stream "
              f"({drift_event_count} eventos de drift em {len(severo_imgs)} imagens); "
              f"aumente --n_drift_imgs ou reduza --drift_events_to_adapt.")

    # ── CSV ──────────────────────────────────────────────────────────
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "idx", "phase", "anomaly_score", "combined_score", "layer3_dist", "is_drift",
        ])
        w.writeheader()
        w.writerows(rows)
    print(f"\n[CSV] {out_csv}")


if __name__ == "__main__":
    main()
