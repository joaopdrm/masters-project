# -*- coding: utf-8 -*-
"""Gera material visual para um post no LinkedIn a partir do checkpoint já
treinado da categoria `bottle` (PaDiM + FeatureExtractor via InferencePipeline).

Não retreina nada: carrega checkpoints/bottle/{padim,detector,adapter}.pt e
roda inferência sobre data/mvtec_anomaly_detection/bottle/test/*.

Saídas em results/bottle/linkedin/:
  showcase.png     - grade com 1 imagem normal + 1 de cada tipo de defeito,
                      original vs. mapa de anomalia (heatmap) sobreposto
  distribuicao.png - dispersão do anomaly_score por classe (normal vs defeitos)
  post_linkedin.txt - texto sugerido para o post, com os números reais calculados

Uso (a partir da raiz do projeto):
    python experimentos/gerar_post_linkedin.py --category bottle
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from padim_drift.inference_pipeline import InferencePipeline

AZUL, VERMELHO, VERDE, CINZA = "#2a78d6", "#d64545", "#1baf7a", "#898781"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": CINZA,
                      "axes.linewidth": 0.6, "figure.dpi": 200})


def collect_by_defect_type(test_dir: Path):
    """Retorna {defect_type: [caminhos]} — uma subpasta por tipo, incl. 'good'."""
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    por_tipo = {}
    for sub in sorted(test_dir.iterdir()):
        if not sub.is_dir():
            continue
        imgs = sorted(p for p in sub.iterdir() if p.suffix.lower() in exts)
        if imgs:
            por_tipo[sub.name] = imgs
    return por_tipo


def overlay_heatmap(ax, img_pil: Image.Image, anomaly_map: np.ndarray, titulo: str, score: float):
    ax.imshow(img_pil)
    ax.imshow(anomaly_map, cmap="jet", alpha=0.45, vmin=anomaly_map.min(), vmax=anomaly_map.max())
    ax.set_title(f"{titulo}\nscore={score:.1f}", fontsize=9)
    ax.axis("off")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--data_root", default="data/mvtec_anomaly_detection")
    parser.add_argument("--load_dir", default=None, help="default: checkpoints/{category}")
    parser.add_argument("--out_dir", default=None, help="default: results/{category}/linkedin")
    args = parser.parse_args()

    load_dir = args.load_dir or f"checkpoints/{args.category}"
    out_dir = Path(args.out_dir or f"results/{args.category}/linkedin")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[LinkedIn] Carregando checkpoint de {load_dir} (categoria={args.category})...")
    pipeline = InferencePipeline.build(device="cpu", model_dir=load_dir)

    test_dir = Path(args.data_root) / args.category / "test"
    por_tipo = collect_by_defect_type(test_dir)
    tipos_defeito = [t for t in por_tipo if t != "good"]
    print(f"[LinkedIn] Tipos de defeito encontrados: {tipos_defeito}")

    # ── Inferência completa (para AUROC/AP reais) ──────────────────────
    scores, labels = [], []
    exemplo_por_tipo = {}  # primeiro resultado de cada tipo, guardado p/ visualização
    for tipo, imgs in por_tipo.items():
        for img_path in imgs:
            resultado = pipeline.infer(str(img_path), verbose=False)
            scores.append(resultado.anomaly_score)
            labels.append(0 if tipo == "good" else 1)
            if tipo not in exemplo_por_tipo:
                exemplo_por_tipo[tipo] = (img_path, resultado)
        print(f"[LinkedIn] {tipo}: {len(imgs)} imagens processadas")

    auroc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)
    scores_np = np.array(scores)
    labels_np = np.array(labels)
    media_normal = scores_np[labels_np == 0].mean()
    media_defeito = scores_np[labels_np == 1].mean()

    print(f"[LinkedIn] N={len(scores)}  AUROC={auroc:.4f}  AP={ap:.4f}  "
          f"score médio normal={media_normal:.2f}  score médio defeito={media_defeito:.2f}")

    # ── Figura 1: showcase (normal + cada defeito, heatmap sobreposto) ──
    painel_tipos = ["good"] + tipos_defeito
    n = len(painel_tipos)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.4))
    if n == 1:
        axes = [axes]
    for ax, tipo in zip(axes, painel_tipos):
        img_path, resultado = exemplo_por_tipo[tipo]
        img_pil = Image.open(img_path).convert("RGB").resize((pipeline.img_size, pipeline.img_size))
        amap = resultado.anomaly_map.squeeze().numpy()
        rotulo = "normal (sem defeito)" if tipo == "good" else tipo.replace("_", " ")
        overlay_heatmap(ax, img_pil, amap, rotulo, resultado.anomaly_score)
    fig.suptitle(f"Detecção de anomalias — MVTec AD / {args.category}  (PaDiM, ResNet-18 congelada)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "showcase.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[LinkedIn] Salvo {out_dir / 'showcase.png'}")

    # ── Figura 2: dispersão dos scores por classe ───────────────────────
    fig, ax = plt.subplots(figsize=(6, 3.6))
    rng = np.random.default_rng(42)
    x_normal = rng.normal(0, 0.05, size=(labels_np == 0).sum())
    x_defeito = rng.normal(1, 0.05, size=(labels_np == 1).sum())
    ax.scatter(x_normal, scores_np[labels_np == 0], color=VERDE, alpha=0.8, label="normal", zorder=3)
    ax.scatter(x_defeito, scores_np[labels_np == 1], color=VERMELHO, alpha=0.8, label="defeito", zorder=3)
    ax.set_xticks([0, 1], ["normal", "defeito"])
    ax.set_ylabel("anomaly score (PaDiM)")
    ax.set_title(f"{args.category}: AUROC={auroc:.3f}  |  AP={ap:.3f}  |  N={len(scores)} imagens", fontsize=10)
    ax.grid(axis="y", color="#e1e0d9", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "distribuicao.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[LinkedIn] Salvo {out_dir / 'distribuicao.png'}")

    # ── Textos sugeridos para o post (PT-BR e EN) ───────────────────────
    n_defeito = int(labels_np.sum())
    n_normal = len(labels_np) - n_defeito
    tipos_pt = ', '.join(tipos_defeito)
    tipos_en = ', '.join(t.replace('_', ' ') for t in tipos_defeito)

    post_pt = f"""🔍 Detecção de anomalias visuais com PaDiM (sem rótulos de defeito)

Rodei meu pipeline de inspeção visual industrial (parte do meu projeto de mestrado)
na categoria "{args.category}" do dataset MVTec AD: {n_normal} imagens normais e
{n_defeito} com defeitos reais ({tipos_pt}).

O modelo usa uma ResNet-18 congelada (sem fine-tuning) para extrair features e
ajusta uma distribuição estatística (Mahalanobis, método PaDiM) só em cima de
imagens SEM defeito — ele nunca vê um defeito durante o treino, e mesmo assim
consegue localizá-los.

📊 Resultados nesta categoria:
• AUROC (nível de imagem): {auroc:.3f}
• Average Precision: {ap:.3f}
• Score médio em imagens normais: {media_normal:.1f}
• Score médio em imagens com defeito: {media_defeito:.1f}

O mapa de calor mostra exatamente onde o modelo "acha" que está o defeito —
sem nunca ter sido treinado para reconhecer aquele tipo específico de falha.

Isso faz parte de um sistema maior que também detecta quando a distribuição dos
dados de produção muda (drift) e adapta o modelo de forma incremental, pensado
para rodar em hardware de borda (edge).

#MachineLearning #ComputerVision #AnomalyDetection #IndustrialAI #EdgeAI #MVTecAD
"""

    post_en = f"""🔍 Visual anomaly detection with PaDiM (no defect labels required)

I ran my industrial visual inspection pipeline (part of my master's thesis project)
on the "{args.category}" category of the MVTec AD dataset: {n_normal} normal images and
{n_defeito} with real defects ({tipos_en}).

The model uses a frozen ResNet-18 (no fine-tuning) to extract features and fits a
statistical distribution (Mahalanobis distance, PaDiM method) using only defect-free
images — it never sees a single defect during training, yet it's still able to
localize them.

📊 Results on this category:
• Image-level AUROC: {auroc:.3f}
• Average Precision: {ap:.3f}
• Mean score on normal images: {media_normal:.1f}
• Mean score on defective images: {media_defeito:.1f}

The heatmap shows exactly where the model "thinks" the defect is — without ever
being trained to recognize that specific type of failure.

This is part of a larger system that also detects when the production data
distribution shifts (drift) and incrementally adapts the model, designed to run
on edge hardware.

#MachineLearning #ComputerVision #AnomalyDetection #IndustrialAI #EdgeAI #MVTecAD
"""

    (out_dir / "post_linkedin_pt.txt").write_text(post_pt, encoding="utf-8")
    (out_dir / "post_linkedin_en.txt").write_text(post_en, encoding="utf-8")
    print(f"[LinkedIn] Salvo {out_dir / 'post_linkedin_pt.txt'}")
    print(f"[LinkedIn] Salvo {out_dir / 'post_linkedin_en.txt'}")
    print("\n--- PT-BR ---\n" + post_pt)
    print("\n--- EN ---\n" + post_en)


if __name__ == "__main__":
    main()
