"""
simulate_drift.py
-----------------
Simula concept drift controlado sobre imagens do MVTec AD.

Alinhado com a Introdução do Mestrado:
  "variações de luminosidade, desgaste de ferramentas e mudanças no processo
   fabril alteram continuamente as características visuais das superfícies
   inspecionadas."

Tipos de drift simulados:
  ┌──────────────────┬──────────────────────────────┬──────────────────────┐
  │ Tipo             │ Transformação                │ Causa industrial     │
  ├──────────────────┼──────────────────────────────┼──────────────────────┤
  │ illumination     │ brightness + contrast        │ Mudança de iluminação│
  │ blur             │ gaussian blur progressivo    │ Desgaste de lente    │
  │ noise            │ ruído gaussiano aditivo      │ Degradação de sensor │
  │ rotation         │ rotação pequena progressiva  │ Variação de posição  │
  │ combined         │ todos juntos (drift severo)  │ Deterioração geral   │
  └──────────────────┴──────────────────────────────┴──────────────────────┘

Stream gerado por categoria:
  Fase 0 — NORMAL:       imagens de treino (good/)         → referência
  Fase 1 — DRIFT LEVE:   imagens boas + drift leve (α=0.3)
  Fase 2 — DRIFT MÉDIO:  imagens boas + drift médio (α=0.6)
  Fase 3 — DRIFT SEVERO: imagens boas + drift severo (α=1.0)

Saída:
  - Tabela de scores de Mahalanobis por camada por fase
  - Gráfico de evolução do drift (--plot)
  - CSV com resultados por imagem

Hipótese verificada:
  - layer1 (textura) dispara primeiro em illumination/blur/noise
  - layer2 (estrutura) dispara em rotation
  - layer3 (semântica) dispara em drift severo/combined

Uso:
  python experimentos/simulate_drift.py --category bottle --data_root data/mvtec_anomaly_detection --plot
  python experimentos/simulate_drift.py --category bottle --drift_types illumination blur noise
"""

import argparse
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageFile, ImageFilter, ImageEnhance
from torchvision import transforms

# Permitir carregar imagens truncadas (dataset MVTec tem alguns ficheiros danificados)
ImageFile.LOAD_TRUNCATED_IMAGES = True

from padim_drift.feature_extractor import FeatureExtractor, get_transform
from padim_drift.drift_detector import DriftDetector, DriftResult


# ──────────────────────────────────────────────
# Transformações de drift
# ──────────────────────────────────────────────

def apply_drift(img: Image.Image, drift_type: str, alpha: float) -> Image.Image:
    """
    Aplica drift a uma imagem PIL com intensidade alpha ∈ [0, 1].

    Args:
        img:        imagem PIL original (normal)
        drift_type: tipo de drift
        alpha:      intensidade 0=sem drift, 1=drift máximo
    """
    if drift_type == "illumination":
        # Simula variação de iluminação: brilho e contraste
        brightness_factor = 1.0 + alpha * 1.5    # [1.0, 2.5]
        contrast_factor   = 1.0 + alpha * 0.8    # [1.0, 1.8]
        img = ImageEnhance.Brightness(img).enhance(brightness_factor)
        img = ImageEnhance.Contrast(img).enhance(contrast_factor)

    elif drift_type == "blur":
        # Simula desgaste de lente / desfoque progressivo
        radius = alpha * 4.0   # [0, 4] pixels
        if radius > 0.1:
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))

    elif drift_type == "noise":
        # Simula degradação de sensor: ruído gaussiano aditivo
        arr = np.array(img).astype(np.float32)
        std = alpha * 60.0     # [0, 60] std do ruído
        noise = np.random.normal(0, std, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    elif drift_type == "rotation":
        # Simula variação de posicionamento/ângulo
        angle = alpha * 15.0   # [0°, 15°]
        if angle > 0.1:
            img = img.rotate(angle, resample=Image.BILINEAR, expand=False)

    elif drift_type == "darkening":
        # Escurecimento progressivo (desgaste da iluminação LED)
        factor = 1.0 - alpha * 0.7   # [1.0, 0.3]
        img = ImageEnhance.Brightness(img).enhance(factor)

    elif drift_type == "combined":
        # Todos os tipos ao mesmo tempo — drift severo
        img = apply_drift(img, "illumination", alpha * 0.5)
        img = apply_drift(img, "blur",         alpha * 0.5)
        img = apply_drift(img, "noise",        alpha * 0.4)
        img = apply_drift(img, "rotation",     alpha * 0.5)

    return img


# ──────────────────────────────────────────────
# Gerador de stream com drift progressivo
# ──────────────────────────────────────────────

class DriftStream:
    """
    Gera um stream ordenado de imagens com drift progressivo.

    Fases:
      0 — normal        alpha=0.0
      1 — drift leve    alpha=0.3
      2 — drift médio   alpha=0.6
      3 — drift severo  alpha=1.0
    """

    PHASES = [
        ("normal",        0.00),
        ("drift_leve",    0.30),
        ("drift_medio",   0.60),
        ("drift_severo",  1.00),
    ]

    def __init__(
        self,
        image_paths: List[str],
        drift_type: str,
        imgs_per_phase: int = 20,
        seed: int = 42,
    ):
        self.drift_type = drift_type
        self.imgs_per_phase = imgs_per_phase
        random.seed(seed)
        # Repetir imagens se necessário para preencher todas as fases
        pool = image_paths * (imgs_per_phase * len(self.PHASES) // len(image_paths) + 1)
        random.shuffle(pool)
        self.pool = pool

    def __iter__(self):
        """
        Yields (phase_name, alpha, pil_image) para cada imagem do stream.
        """
        idx = 0
        for phase_name, alpha in self.PHASES:
            count = 0
            while count < self.imgs_per_phase:
                path = self.pool[idx % len(self.pool)]
                idx += 1
                try:
                    img = Image.open(path).convert("RGB")
                    drifted = apply_drift(img, self.drift_type, alpha)
                    yield phase_name, alpha, drifted
                    count += 1
                except Exception:
                    continue


# ──────────────────────────────────────────────
# Execução do teste
# ──────────────────────────────────────────────

def run_simulation(args):
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"

    print(f"\n{'='*65}")
    print(f"  Simulação de Drift — categoria: {args.category}")
    print(f"  Tipos: {args.drift_types}  |  Device: {device}")
    print(f"{'='*65}\n")

    # ── Extractor ──────────────────────────────────────────
    extractor = FeatureExtractor(
        backbone_name=args.backbone,
        output_size=(args.feat_size, args.feat_size),
        device=device,
    )
    layer_channels = extractor.get_layer_channels()
    base_transform = get_transform(args.img_size)

    # Transform SEM normalização para poder aplicar drift na imagem PIL
    to_tensor_norm = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    def extract_pil(pil_img: Image.Image) -> Dict[str, torch.Tensor]:
        x = to_tensor_norm(pil_img).unsqueeze(0).to(device)
        return extractor.extract_per_layer(x)

    # ── Imagens de treino → referência ─────────────────────
    train_dir = os.path.join(args.data_root, args.category, "train", "good")
    train_paths = _collect(train_dir)
    assert train_paths, f"Sem imagens em {train_dir}"
    print(f"[1/3] Construindo referência com {len(train_paths)} imagens normais...")

    detector = DriftDetector(
        layer_channels=layer_channels,
        proj_dim=args.proj_dim,
        window_size=args.window_size,
        percentile=99.0,
        device=device,
    )
    train_feats = []
    for p in train_paths:
        try:
            train_feats.append(extract_pil(Image.open(p).convert("RGB")))
        except Exception:
            pass  # ignorar imagens corrompidas
    detector.build_reference(train_feats, verbose=True)

    print(f"\n  Estatísticas por camada (dados de treino normais):")
    for layer, stats in detector.get_train_distance_stats().items():
        sem = DriftDetector.LAYER_SEMANTICS.get(layer, "")
        print(f"    {layer} ({sem}): média={stats['mean']:.3f}  p99={stats['p99']:.3f}")
    print(f"  Limiar combinado: {detector.drift_threshold:.4f}\n")

    # ── Imagens de teste (good/) → stream com drift ─────────
    test_good_dir = os.path.join(args.data_root, args.category, "test", "good")
    test_paths = _collect(test_good_dir)
    if not test_paths:
        # Fallback: usar subset das imagens de treino
        test_paths = train_paths[:50]

    # ── Loop por tipo de drift ─────────────────────────────
    print(f"[2/3] Simulando {len(args.drift_types)} tipo(s) de drift...\n")

    # Resultados: {drift_type: {phase_name: [DriftResult]}}
    all_results: Dict[str, Dict[str, List[DriftResult]]] = {}

    for drift_type in args.drift_types:
        print(f"  ── Drift tipo: [{drift_type}] ──────────────────────────")
        detector.reset_window()
        detector.reset_outlier_buffer()

        stream = DriftStream(
            test_paths,
            drift_type=drift_type,
            imgs_per_phase=args.imgs_per_phase,
            seed=42,
        )

        phase_results: Dict[str, List[DriftResult]] = {
            ph: [] for ph, _ in DriftStream.PHASES
        }

        for phase_name, alpha, pil_img in stream:
            per_layer = extract_pil(pil_img)
            result = detector.update(per_layer)
            phase_results[phase_name].append(result)

        all_results[drift_type] = phase_results

        # Tabela por fase
        print(f"  {'Fase':<16} {'Score med':>10} {'Score max':>10} "
              f"{'Drift%':>8}  Camadas mais ativas")
        print(f"  {'─'*16} {'─'*10} {'─'*10} {'─'*8}  {'─'*30}")

        for phase_name, alpha in DriftStream.PHASES:
            results = phase_results[phase_name]
            scores  = [r.combined_score for r in results]
            n_drift = sum(r.is_drift for r in results)

            # Camada com maior distância média nesta fase
            layer_means = {
                l: np.mean([r.layer_distances[l] for r in results])
                for l in detector.layer_names
            }
            top_layer = max(layer_means, key=layer_means.get)
            top_sem   = DriftDetector.LAYER_SEMANTICS.get(top_layer, top_layer)

            print(
                f"  {phase_name:<16} {np.mean(scores):>10.3f} {np.max(scores):>10.3f} "
                f"{100*n_drift/len(results):>7.0f}%  "
                f"{top_layer} ({top_sem}) = {layer_means[top_layer]:.3f}"
            )

        # Verificação da hipótese por camada
        print(f"\n  Evolução por camada (distância média por fase):")
        header = f"  {'Camada':<20}"
        for ph, _ in DriftStream.PHASES:
            header += f"  {ph:>14}"
        print(header)
        for layer in detector.layer_names:
            sem = DriftDetector.LAYER_SEMANTICS.get(layer, "")
            row = f"  {layer} ({sem[:10]})".ljust(20)
            for ph, _ in DriftStream.PHASES:
                dists = [r.layer_distances[layer] for r in phase_results[ph]]
                row += f"  {np.mean(dists):>14.3f}"
            print(row)
        print()

    # ── Resumo comparativo ────────────────────────────────
    print(f"[3/3] Resumo — detecção por tipo de drift\n{'─'*65}")
    print(f"  {'Drift type':<16} {'Normal%':>8} {'Leve%':>8} {'Médio%':>8} {'Severo%':>9}")
    print(f"  {'─'*16} {'─'*8} {'─'*8} {'─'*8} {'─'*9}")
    for drift_type in args.drift_types:
        pr = all_results[drift_type]
        phases = [ph for ph, _ in DriftStream.PHASES]
        row = f"  {drift_type:<16}"
        for ph in phases:
            results = pr[ph]
            pct = 100 * sum(r.is_drift for r in results) / len(results)
            row += f"  {pct:>7.0f}%"
        print(row)

    # Verificação da hipótese principal:
    _verify_layer_hypothesis(all_results, detector)

    # ── Plot ──────────────────────────────────────────────
    if args.plot:
        _plot(all_results, detector, args.category, args.drift_types)

    # ── CSV ───────────────────────────────────────────────
    if args.results_csv:
        _write_csv(all_results, detector, args.results_csv)


def _verify_layer_hypothesis(
    all_results: Dict[str, Dict[str, List[DriftResult]]],
    detector: DriftDetector,
):
    """
    Verifica a hipótese: camadas diferentes devem ser mais sensíveis
    a diferentes tipos de drift.
    """
    print(f"\n  Verificação de hipótese:")
    for drift_type, phase_results in all_results.items():
        severo = phase_results["drift_severo"]
        normal = phase_results["normal"]
        sensitivities = {}
        for layer in detector.layer_names:
            mean_severo = np.mean([r.layer_distances[layer] for r in severo])
            mean_normal = np.mean([r.layer_distances[layer] for r in normal])
            sensitivities[layer] = mean_severo / max(mean_normal, 1e-6)
        most_sensitive = max(sensitivities, key=sensitivities.get)
        sem = DriftDetector.LAYER_SEMANTICS.get(most_sensitive, "")
        print(
            f"    [{drift_type:<14}] camada mais sensível: "
            f"{most_sensitive} ({sem})  "
            f"ratio={sensitivities[most_sensitive]:.2f}x"
        )


def _plot(
    all_results: Dict[str, Dict[str, List[DriftResult]]],
    detector: DriftDetector,
    category: str,
    drift_types: List[str],
):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Plot] matplotlib não instalado.")
        return

    n_types  = len(drift_types)
    n_layers = len(detector.layer_names)
    fig, axes = plt.subplots(
        n_layers, n_types,
        figsize=(5 * n_types, 3.5 * n_layers),
        squeeze=False,
    )
    fig.suptitle(
        f"Evolução do Drift por Camada Intermediária — {category.capitalize()}",
        fontsize=13, fontweight="bold",
    )

    phase_labels = [ph for ph, _ in DriftStream.PHASES]
    alphas_x     = [a  for _, a  in DriftStream.PHASES]
    colors = plt.cm.tab10.colors

    for col, drift_type in enumerate(drift_types):
        pr = all_results[drift_type]
        for row, layer in enumerate(detector.layer_names):
            ax = axes[row][col]
            sem = DriftDetector.LAYER_SEMANTICS.get(layer, "")

            means = [
                np.mean([r.layer_distances[layer] for r in pr[ph]])
                for ph in phase_labels
            ]
            stds  = [
                np.std([r.layer_distances[layer] for r in pr[ph]])
                for ph in phase_labels
            ]

            ax.plot(
                alphas_x, means,
                marker="o", linewidth=2,
                color=colors[row % len(colors)],
                label=f"{layer}",
            )
            ax.fill_between(
                alphas_x,
                [m - s for m, s in zip(means, stds)],
                [m + s for m, s in zip(means, stds)],
                alpha=0.2, color=colors[row % len(colors)],
            )
            ax.axhline(
                detector.drift_threshold, color="red",
                linestyle="--", linewidth=1.2, label=f"Limiar ({detector.drift_threshold:.3f})",
            )
            ax.set_xticks(alphas_x)
            ax.set_xticklabels(phase_labels, rotation=15, fontsize=7)
            ax.set_ylabel("Mahalanobis", fontsize=8)
            ax.set_title(f"{drift_type} | {layer} ({sem})", fontsize=8)
            ax.legend(fontsize=6)
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    out = f"results/drift_simulation_{category}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\n[Plot] Salvo em {out}")


def _write_csv(
    all_results: Dict[str, Dict[str, List[DriftResult]]],
    detector: DriftDetector,
    csv_path: str,
):
    import csv
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    layer_names = detector.layer_names
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["drift_type", "phase", "img_idx", "combined_score", "is_drift"]
        header += [f"dist_{l}" for l in layer_names]
        writer.writerow(header)
        for drift_type, phase_results in all_results.items():
            for phase_name, results in phase_results.items():
                for r in results:
                    row = [
                        drift_type, phase_name, r.img_idx,
                        f"{r.combined_score:.4f}", r.is_drift,
                    ]
                    row += [f"{r.layer_distances[l]:.4f}" for l in layer_names]
                    writer.writerow(row)
    print(f"[CSV] Salvo em {csv_path}")


def _collect(directory: str) -> List[str]:
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    paths = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            if Path(f).suffix.lower() in exts:
                paths.append(os.path.join(root, f))
    return paths


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Simulação de concept drift controlado sobre MVTec AD"
    )
    parser.add_argument("--category",      default="bottle")
    parser.add_argument("--data_root",     default="data/mvtec_anomaly_detection")
    parser.add_argument("--backbone",      default="resnet18",
                        choices=["resnet18", "mobilenet_v2"])
    parser.add_argument("--img_size",      type=int, default=224)
    parser.add_argument("--feat_size",     type=int, default=56)
    parser.add_argument("--proj_dim",      type=int, default=32)
    parser.add_argument("--window_size",   type=int, default=10)
    parser.add_argument("--imgs_per_phase",type=int, default=20,
                        help="Imagens por fase do stream (normal/leve/medio/severo)")
    parser.add_argument(
        "--drift_types", nargs="+",
        default=["illumination", "blur", "noise", "rotation", "darkening", "combined"],
        choices=["illumination", "blur", "noise", "rotation", "darkening", "combined"],
        help="Tipos de drift a simular",
    )
    parser.add_argument("--results_csv",   default="results/drift_simulation.csv")
    parser.add_argument("--plot",          action="store_true")
    parser.add_argument("--cuda",          action="store_true")
    args = parser.parse_args()

    run_simulation(args)
