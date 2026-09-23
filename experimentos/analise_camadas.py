"""Extrai dominancia por camada a partir dos logs ja gerados de simulate_drift.

Entrada: results/<cat>/simulate_drift_<cat>.log para todas as categorias
         do MVTec AD ja processadas. Logs podem estar em UTF-8 ou UTF-16
         (read_log detecta automaticamente).

Saidas:
  - results/analise_camadas.csv  (linhas: categoria,drift,fase,layer1,layer2,layer3,
                                   l1_ratio,l2_ratio,l3_ratio,dominante)
  - results/analise_camadas_resumo.csv (categoria,drift,layer_dominante_severo,
                                         ratio_dom, margem_sobre_segundo)
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

CATEGORIES = {
    cat: Path(f"results/{cat}/simulate_drift_{cat}.log")
    for cat in [
        "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
        "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
        "wood", "zipper",
    ]
}

PHASES = ["normal", "drift_leve", "drift_medio", "drift_severo"]
LAYERS = ["layer1", "layer2", "layer3"]

# Regex para a linha de p99 de referencia: "    layer1 (textura/iluminacao): media=0.907  p99=1.770"
RE_REF = re.compile(r"layer(\d)\s*\([^)]*\):\s*m[eé]dia=([\d.]+)\s+p99=([\d.]+)")
# Cabecalho de bloco de drift: "  -- Drift tipo: [illumination] --..."
RE_DRIFT_HDR = re.compile(r"Drift tipo:\s*\[([a-z_]+)\]")
# Linhas da tabela "Evolucao por camada": "  layer1 (textura/il)           2.823    8.676   12.466   14.900"
RE_LAYER_ROW = re.compile(
    r"layer(\d)\s*\([^)]*\)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)"
)


def read_log(path: Path) -> str:
    raw = path.read_bytes()
    # Auto-detecta UTF-16 LE/BE via BOM ou padrao de zeros
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    if len(raw) > 4 and raw[1] == 0 and raw[3] == 0:
        return raw.decode("utf-16-le")
    return raw.decode("utf-8", errors="replace")


def parse_log(text: str) -> tuple[dict[str, float], dict[str, dict[str, dict[str, float]]]]:
    """Retorna (ref_p99_por_layer, {drift: {fase: {layer: dist}}}).

    Heuristica: a primeira ocorrencia de p99 para cada layer e a calibracao
    de referencia. Depois, dentro de cada bloco de drift, a tabela
    "Evolucao por camada" contem uma linha por layer com os 4 valores de fase.
    """
    ref_p99: dict[str, float] = {}
    for m in RE_REF.finditer(text):
        layer = f"layer{m.group(1)}"
        if layer not in ref_p99:  # so a primeira (calibracao)
            ref_p99[layer] = float(m.group(3))

    per_drift: dict[str, dict[str, dict[str, float]]] = {}
    # Split por blocos de drift
    pieces = re.split(r"Drift tipo:\s*\[", text)
    for piece in pieces[1:]:
        # nome do drift ate o ]
        name_match = re.match(r"([a-z_]+)\]", piece)
        if not name_match:
            continue
        drift = name_match.group(1)
        # Pegar APENAS a primeira tabela "Evolucao por camada" dentro deste piece
        evo_split = piece.split("Evolu", 1)
        if len(evo_split) < 2:
            continue
        evo_text = evo_split[1]
        # Cortar no proximo bloco se aparecer
        evo_text = re.split(r"Drift tipo:\s*\[|\[3/3\]|Resumo", evo_text)[0]
        per_drift.setdefault(drift, {})
        for m in RE_LAYER_ROW.finditer(evo_text):
            layer = f"layer{m.group(1)}"
            vals = [float(m.group(i)) for i in range(2, 6)]
            for phase, v in zip(PHASES, vals):
                per_drift[drift].setdefault(phase, {})[layer] = v
    return ref_p99, per_drift


def write_csvs(rows_detail: list[dict], rows_summary: list[dict]) -> None:
    out_dir = Path("results")
    detail_path = out_dir / "analise_camadas.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "categoria", "drift", "fase",
                "layer1", "layer2", "layer3",
                "l1_ratio", "l2_ratio", "l3_ratio",
                "dominante",
            ],
        )
        w.writeheader()
        w.writerows(rows_detail)

    sum_path = out_dir / "analise_camadas_resumo.csv"
    with sum_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "categoria", "drift",
                "layer_dom_severo", "ratio_dom",
                "segundo", "ratio_segundo", "margem",
            ],
        )
        w.writeheader()
        w.writerows(rows_summary)
    print(f"[ok] {detail_path}")
    print(f"[ok] {sum_path}")


def main() -> None:
    rows_detail: list[dict] = []
    rows_summary: list[dict] = []

    for cat, path in CATEGORIES.items():
        if not path.exists():
            print(f"[skip] {cat}: log nao encontrado em {path}")
            continue
        text = read_log(path)
        ref, per_drift = parse_log(text)
        if not ref or len(ref) < 3:
            print(f"[warn] {cat}: referencia p99 incompleta -> {ref}")
            continue
        print(f"[{cat}] ref p99: " + ", ".join(f"{l}={ref[l]:.3f}" for l in LAYERS))

        for drift, phases in per_drift.items():
            for phase, layers_dist in phases.items():
                if set(layers_dist) != set(LAYERS):
                    continue
                ratios = {l: layers_dist[l] / ref[l] for l in LAYERS}
                dom = max(ratios, key=ratios.get)
                rows_detail.append({
                    "categoria": cat,
                    "drift": drift,
                    "fase": phase,
                    "layer1": f"{layers_dist['layer1']:.4f}",
                    "layer2": f"{layers_dist['layer2']:.4f}",
                    "layer3": f"{layers_dist['layer3']:.4f}",
                    "l1_ratio": f"{ratios['layer1']:.4f}",
                    "l2_ratio": f"{ratios['layer2']:.4f}",
                    "l3_ratio": f"{ratios['layer3']:.4f}",
                    "dominante": dom,
                })
            # Resumo: olha apenas drift_severo
            sev = phases.get("drift_severo")
            if sev and set(sev) == set(LAYERS):
                ratios = {l: sev[l] / ref[l] for l in LAYERS}
                ordered = sorted(ratios.items(), key=lambda kv: kv[1], reverse=True)
                dom_l, dom_r = ordered[0]
                sec_l, sec_r = ordered[1]
                rows_summary.append({
                    "categoria": cat,
                    "drift": drift,
                    "layer_dom_severo": dom_l,
                    "ratio_dom": f"{dom_r:.3f}",
                    "segundo": sec_l,
                    "ratio_segundo": f"{sec_r:.3f}",
                    "margem": f"{(dom_r - sec_r):.3f}",
                })

    write_csvs(rows_detail, rows_summary)


if __name__ == "__main__":
    main()
