"""
test_drift.py
-------------
Script de validação experimental da detecção de concept drift.

Estratégia de teste (sem anotações de drift necessárias):
  - Fase NORMAL:   imagens de treino (good/) passam pelo detector
                   → espera-se score combinado BAIXO
  - Fase DRIFT:    imagens de teste defeituosas (broken_large/, contamination/...)
                   → espera-se score combinado ALTO (mesmo sem usar o rótulo)

O teste valida que o sistema detecta mudança de distribuição nos mapas de
features intermediários ANTES de qualquer predição de anomalia.

Uso:
    python experimentos/test_drift.py --category bottle --data_root data/mvtec_anomaly_detection
    python experimentos/test_drift.py --category bottle --data_root data/mvtec_anomaly_detection --plot
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from padim_drift.feature_extractor import FeatureExtractor, get_transform
from padim_drift.drift_detector import DriftDetector, DriftResult
from PIL import Image


# ──────────────────────────────────────────────
# Utilitários
# ──────────────────────────────────────────────

def collect_images(directory: str, limit: int = 0) -> List[str]:
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    paths = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            if Path(f).suffix.lower() in exts:
                paths.append(os.path.join(root, f))
    return paths[:limit] if limit > 0 else paths


def extract_per_layer_from_path(
    path: str,
    extractor: FeatureExtractor,
    transform,
    device: str,
) -> Dict[str, torch.Tensor]:
    img = Image.open(path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    return extractor.extract_per_layer(x)


# ──────────────────────────────────────────────
# Teste principal
# ──────────────────────────────────────────────

def run_test(args):
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    transform = get_transform(args.img_size)

    print(f"\n{'='*60}")
    print(f"  Teste de Drift — categoria: {args.category}")
    print(f"  Backbone: {args.backbone}  |  Device: {device}")
    print(f"{'='*60}\n")

    # ── 1. Construir extractor ──────────────────────────────
    extractor = FeatureExtractor(
        backbone_name=args.backbone,
        output_size=(args.feat_size, args.feat_size),
        device=device,
    )
    layer_channels = extractor.get_layer_channels()
    print(f"Camadas monitoradas: {layer_channels}\n")

    # ── 2. Construir detector ───────────────────────────────
    detector = DriftDetector(
        layer_channels=layer_channels,
        proj_dim=args.proj_dim,
        window_size=args.window_size,
        percentile=args.percentile,
        device=device,
    )

    # ── 3. Treinar referência com imagens normais ───────────
    train_dir = os.path.join(args.data_root, args.category, "train", "good")
    train_paths = collect_images(train_dir)
    assert train_paths, f"Nenhuma imagem encontrada em {train_dir}"

    print(f"[1/4] Construindo referência com {len(train_paths)} imagens normais...")
    train_feats = [
        extract_per_layer_from_path(p, extractor, transform, device)
        for p in train_paths
    ]
    detector.build_reference(train_feats, verbose=True)

    # Estatísticas de treino por camada
    print("\n--- Estatísticas de distância de treino ---")
    for layer, stats in detector.get_train_distance_stats().items():
        sem = DriftDetector.LAYER_SEMANTICS.get(layer, "")
        print(
            f"  {layer} ({sem}): "
            f"média={stats['mean']:.3f}  std={stats['std']:.3f}  "
            f"p99={stats['p99']:.3f}  max={stats['max']:.3f}"
        )
    print(f"\n  Limiar combinado: {detector.drift_threshold:.4f}\n")

    # ── 4. Fase NORMAL (subset de treino, não visto) ────────
    # Usar últimas 20 imagens de treino como "normal stream"
    normal_paths = train_paths[-min(20, len(train_paths)):]
    print(f"[2/4] Fase NORMAL: {len(normal_paths)} imagens do conjunto de treino...")

    normal_results: List[DriftResult] = []
    # Reset para simulação limpa
    detector.reset_window()
    for p in normal_paths:
        feat = extract_per_layer_from_path(p, extractor, transform, device)
        r = detector.update(feat)
        normal_results.append(r)

    normal_combined = [r.combined_score for r in normal_results]
    normal_drift_count = sum(r.is_drift for r in normal_results)
    print(
        f"  Score combinado: média={np.mean(normal_combined):.3f}  "
        f"max={np.max(normal_combined):.3f}"
    )
    print(f"  Alarmes de drift (falsos positivos): {normal_drift_count}/{len(normal_results)}")

    # Breakdown por camada
    for layer in detector.layer_names:
        sem = DriftDetector.LAYER_SEMANTICS.get(layer, "")
        dists = [r.layer_distances[layer] for r in normal_results]
        print(
            f"    {layer} ({sem}): "
            f"média={np.mean(dists):.3f}  max={np.max(dists):.3f}"
        )

    # ── 5. Fase DRIFT (imagens defeituosas de teste) ────────
    test_base = os.path.join(args.data_root, args.category, "test")
    defect_dirs = [
        d for d in os.listdir(test_base)
        if os.path.isdir(os.path.join(test_base, d)) and d != "good"
    ]

    if not defect_dirs:
        print("\n[AVISO] Nenhuma pasta de defeito encontrada em test/")
        return

    print(f"\n[3/4] Fase DRIFT: defeitos disponíveis → {defect_dirs}")
    print()

    all_drift_results: Dict[str, List[DriftResult]] = {}
    detector.reset_window()  # janela limpa para nova fase

    for defect_type in sorted(defect_dirs):
        defect_dir = os.path.join(test_base, defect_type)
        defect_paths = collect_images(defect_dir, limit=args.max_per_defect)
        if not defect_paths:
            continue

        print(f"  Defeito: [{defect_type}]  ({len(defect_paths)} imagens)")
        results: List[DriftResult] = []
        detector.reset_window()  # janela independente por tipo de defeito

        for p in defect_paths:
            feat = extract_per_layer_from_path(p, extractor, transform, device)
            r = detector.update(feat)
            results.append(r)

        all_drift_results[defect_type] = results
        combined_scores = [r.combined_score for r in results]
        drift_alarms = sum(r.is_drift for r in results)

        print(
            f"    Score combinado: média={np.mean(combined_scores):.3f}  "
            f"max={np.max(combined_scores):.3f}"
        )
        print(
            f"    Alarmes de drift: {drift_alarms}/{len(results)}  "
            f"({100*drift_alarms/len(results):.0f}%)"
        )

        # Quais camadas disparam mais
        for layer in detector.layer_names:
            sem = DriftDetector.LAYER_SEMANTICS.get(layer, "")
            dists = [r.layer_distances[layer] for r in results]
            above = sum(d > detector.drift_threshold for d in dists)
            print(
                f"      {layer} ({sem}): "
                f"média={np.mean(dists):.3f}  "
                f"acima-do-limiar={above}/{len(dists)}"
            )
        print()

    # ── 6. Resumo comparativo ───────────────────────────────
    print(f"[4/4] Resumo comparativo\n{'─'*55}")
    print(f"  {'Fase':<25} {'Score médio':>12} {'Score máx':>10} {'Drift%':>8}")
    print(f"  {'─'*25} {'─'*12} {'─'*10} {'─'*8}")
    print(
        f"  {'NORMAL (treino)':<25} "
        f"{np.mean(normal_combined):>12.3f} "
        f"{np.max(normal_combined):>10.3f} "
        f"{100*normal_drift_count/len(normal_results):>7.0f}%"
    )
    for defect_type, results in sorted(all_drift_results.items()):
        scores = [r.combined_score for r in results]
        n_drift = sum(r.is_drift for r in results)
        print(
            f"  {defect_type:<25} "
            f"{np.mean(scores):>12.3f} "
            f"{np.max(scores):>10.3f} "
            f"{100*n_drift/len(scores):>7.0f}%"
        )
    print(f"\n  Limiar de drift: {detector.drift_threshold:.4f}")
    print(
        f"\n  [CONCLUSÃO] O sistema {'DETECTA' if _check_separation(normal_combined, all_drift_results, detector.drift_threshold) else 'NAO detecta claramente'} "
        f"separação entre imagens normais e defeituosas nos mapas de features intermediários."
    )

    # ── 7. Plot (opcional) ──────────────────────────────────
    if args.plot:
        _plot_results(
            normal_combined,
            all_drift_results,
            detector.drift_threshold,
            detector.layer_names,
            normal_results,
            args.category,
        )


def _check_separation(
    normal_scores: List[float],
    drift_results: Dict[str, List[DriftResult]],
    threshold: float,
) -> bool:
    """Verifica se a separação entre normal e derivado é estatisticamente clara."""
    if not drift_results:
        return False
    all_drift_scores = [
        r.combined_score
        for results in drift_results.values()
        for r in results
    ]
    # Critério: média de drift > threshold E média normal < threshold
    return (
        np.mean(all_drift_scores) > threshold
        and np.mean(normal_scores) < threshold
    )


def _plot_results(
    normal_combined: List[float],
    all_drift_results: Dict[str, List[DriftResult]],
    threshold: float,
    layer_names: List[str],
    normal_results: List[DriftResult],
    category: str,
):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("[Plot] matplotlib não instalado. Ignorando plots.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Detecção de Drift por Camada Intermediária — {category.capitalize()}",
        fontsize=13, fontweight="bold",
    )

    # — Gráfico 1: Score combinado normal vs. defeito ————
    ax = axes[0]
    ax.plot(normal_combined, color="steelblue", linewidth=1.2, label="Normal (treino)")
    offset = len(normal_combined)
    colors = plt.cm.tab10.colors
    for i, (dtype, results) in enumerate(sorted(all_drift_results.items())):
        scores = [r.combined_score for r in results]
        xs = range(offset, offset + len(scores))
        ax.plot(list(xs), scores, color=colors[i % 10], linewidth=1.2, label=dtype)
        offset += len(scores)

    ax.axhline(threshold, color="red", linestyle="--", linewidth=1.5, label=f"Limiar ({threshold:.3f})")
    ax.axvline(len(normal_combined), color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("Índice da imagem")
    ax.set_ylabel("Score combinado (Mahalanobis)")
    ax.set_title("Score combinado ao longo do stream")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # — Gráfico 2: Boxplot por camada (normal vs. todos os defeitos) ————
    ax2 = axes[1]
    data_to_plot = []
    tick_labels = []

    for layer in layer_names:
        sem = DriftDetector.LAYER_SEMANTICS.get(layer, layer)
        normal_layer = [r.layer_distances[layer] for r in normal_results]
        drift_layer = [
            r.layer_distances[layer]
            for results in all_drift_results.values()
            for r in results
        ]
        data_to_plot.append(normal_layer)
        tick_labels.append(f"{layer}\n(normal)")
        data_to_plot.append(drift_layer)
        tick_labels.append(f"{layer}\n(defeito)")

    bp = ax2.boxplot(data_to_plot, patch_artist=True, notch=False)
    # Coloração alternada normal/defeito
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor("steelblue" if i % 2 == 0 else "tomato")
        patch.set_alpha(0.7)

    ax2.axhline(threshold, color="red", linestyle="--", linewidth=1.5, label=f"Limiar ({threshold:.3f})")
    ax2.set_xticks(range(1, len(tick_labels) + 1))
    ax2.set_xticklabels(tick_labels, fontsize=7)
    ax2.set_ylabel("Distância de Mahalanobis")
    ax2.set_title("Distribuição por camada intermediária")
    normal_patch = mpatches.Patch(color="steelblue", alpha=0.7, label="Normal")
    drift_patch = mpatches.Patch(color="tomato", alpha=0.7, label="Defeito/Drift")
    ax2.legend(handles=[normal_patch, drift_patch], fontsize=8)
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = f"results/drift_test_{category}.png"
    Path("results").mkdir(exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n[Plot] Salvo em {out_path}")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validação experimental da detecção de drift por camada intermediária"
    )
    parser.add_argument("--category",       default="bottle")
    parser.add_argument("--data_root",      default="data/mvtec_anomaly_detection")
    parser.add_argument("--backbone",       default="resnet18",
                        choices=["resnet18", "mobilenet_v2"])
    parser.add_argument("--img_size",       type=int, default=224)
    parser.add_argument("--feat_size",      type=int, default=56)
    parser.add_argument("--proj_dim",       type=int, default=32,
                        help="Dimensão da projeção aleatória por camada")
    parser.add_argument("--window_size",    type=int, default=10,
                        help="Janela deslizante (menor = mais rápido de detectar)")
    parser.add_argument("--percentile",     type=float, default=99.0,
                        help="Percentil para calibração do limiar")
    parser.add_argument("--max_per_defect", type=int, default=20,
                        help="Máximo de imagens por tipo de defeito")
    parser.add_argument("--cuda",           action="store_true")
    parser.add_argument("--plot",           action="store_true",
                        help="Gerar gráficos comparativos (requer matplotlib)")
    args = parser.parse_args()

    run_test(args)
