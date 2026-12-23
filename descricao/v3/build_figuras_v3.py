# -*- coding: utf-8 -*-
"""Gera as figuras da versao 3 da dissertacao a partir dos resultados da
comparacao homogenea (results/<cat>/comparacao_homogenea_imagens.csv).

Saidas em descricao/v3/figuras/:
  fig_camadas_<cat>.png     razao distancia/p99 por camada ao longo das fases,
                            um painel por tipo de desvio (15 categorias MVTec)

Cores: tres primeiros slots da paleta categorica de referencia (azul, laranja,
aqua), validados em todos os pares para daltonismo; como o aqua tem contraste
< 3:1 em fundo claro, toda figura traz legenda e marcadores distintos, e os
valores completos estao nas tabelas do texto.

Uso (a partir da raiz do projeto):
    python descricao/v3/build_figuras_v3.py
"""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figuras"
OUT.mkdir(parents=True, exist_ok=True)

AZUL, LARANJA, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA2, GRADE = "#0b0b0b", "#52514e", "#dcdad4"
CM = 1 / 2.54
LARGURA = 15.5 * CM

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": TINTA2, "axes.labelcolor": TINTA, "text.color": TINTA,
    "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.linewidth": 0.6,
    "savefig.dpi": 300,
})

TIPOS = ["illumination", "darkening", "blur", "noise", "rotation", "combined"]
FASES = ["normal", "drift_leve", "drift_medio", "drift_severo"]
ROT_FASE = ["normal", "leve", "médio", "severo"]
CAMADAS = [("layer1", AZUL, "o"), ("layer2", LARANJA, "s"), ("layer3", AQUA, "^")]


def ler(p: Path):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def eixo_limpo(ax, grade_eixo="x"):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis=grade_eixo, color=GRADE, linewidth=0.5)
    ax.set_axisbelow(True)




def fig_camadas(cat: str):
    arq = ROOT / "results" / cat / "comparacao_homogenea_imagens.csv"
    if not arq.exists():
        return
    acc = defaultdict(list)
    for r in ler(arq):
        for l, _, _ in CAMADAS:
            acc[(r["drift_type"], r["fase"], l)].append(float(r[f"r_{l}"]))
    fig, axs = plt.subplots(2, 3, figsize=(LARGURA, 8.6 * CM), sharex=True)
    for ax, tipo in zip(axs.flat, TIPOS):
        for l, cor, marca in CAMADAS:
            ys = [mean(acc[(tipo, f, l)]) for f in FASES]
            ax.plot(range(4), ys, color=cor, marker=marca, markersize=3.5, linewidth=1.2,
                    label=l)
        ax.axhline(1.0, color=TINTA2, linewidth=0.7, linestyle="--")
        ax.set_title(tipo, loc="left", color=TINTA)
        ax.set_xticks(range(4))
        ax.set_xticklabels(ROT_FASE)
        ax.set_ylim(bottom=0)
        eixo_limpo(ax, "y")
    for ax in axs[:, 0]:
        ax.set_ylabel("distância / p99")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=TINTA2, linewidth=0.7, linestyle="--"))
    labels.append("p99 de referência")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4,
               frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_camadas_{cat}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    # a v3 usa apenas as curvas por camada (Figuras 5, 6 e D.1 a D.13)
    cats = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
            "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
    for c in cats:
        fig_camadas(c)
    print(f"[FigurasV3] figuras em {OUT}")


if __name__ == "__main__":
    main()
