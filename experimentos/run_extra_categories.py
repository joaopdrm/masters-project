"""
run_extra_categories.py
-----------------------
Estende a pipeline de deteccao de drift para mais categorias do MVTec AD,
reutilizando os scripts existentes (main.py, simulate_drift.py, test_drift.py,
baseline_traditional.py, baseline_driftlens.py) SEM modificar a logica dos
detectores.

Para cada categoria informada:
  1. Treina PaDiM + DriftDetector (main.py train)   -> checkpoints/<cat>/
  2. Roda test_drift.py --plot                       -> results/<cat>/drift_test_<cat>.png
  3. Roda simulate_drift.py --plot                   -> results/<cat>/drift_simulation_<cat>.png
  4. Roda baseline_traditional.py (river)            -> results/<cat>/baseline_comparison.csv + .log
  5. Roda baseline_driftlens.py (DriftLens oficial)  -> results/<cat>/baseline_driftlens.csv + .log

Ao final, gera results/summary_all_categories.md com a tabela agregada de
todas as categorias (incluindo bottle, se ja existir o CSV).

Uso:
    python experimentos/run_extra_categories.py
    python experimentos/run_extra_categories.py --categories carpet transistor hazelnut
    python experimentos/run_extra_categories.py --skip_train       # so re-roda baselines
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
DATA_ROOT_DEFAULT = "data/mvtec_anomaly_detection"

# Categorias reais do MVTec AD — usado para filtrar pastas de arquivo/lixo
# (ex.: results/antigos_results/) na auto-descoberta do summary.
MVTEC_CATEGORIES = {
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
    "wood", "zipper",
}

# Justificativa textual usada no summary
JUSTIFY: Dict[str, str] = {
    "bottle":     "objeto rigido industrial (categoria base usada para desenvolvimento).",
    "carpet":     "textura pura, sem forma rigida; drift de iluminacao/blur "
                  "atinge a distribuicao de features de forma qualitativamente "
                  "diferente de objetos.",
    "transistor": "objeto rigido com defeitos estruturais finos (misplace, "
                  "bent_lead, cut_lead, damaged_case); amplamente citado na "
                  "literatura de MVTec AD.",
    "hazelnut":   "objeto natural com maior variacao intra-classe entre pecas "
                  "normais e defeitos do tipo crack/cut/hole/print; o caso "
                  "mais desafiador da selecao.",
    "cable":      "objeto rigido multi-fio; defeitos de posicionamento e cor "
                  "dos condutores testam sensibilidade estrutural (layer2).",
    "capsule":    "objeto pequeno farmaceutico; defeitos de impressao/rachadura "
                  "com baixo contraste em relacao ao fundo.",
    "grid":       "textura regular repetitiva (metal); drift estrutural "
                  "(rotation/blur) tende a interagir com a periodicidade do padrao.",
    "leather":    "textura organica (couro); variacao natural de superficie "
                  "similar a carpet, mas com relevo irregular.",
    "metal_nut":  "objeto rigido industrial pequeno, invariante a rotacao; "
                  "testa se o detector confunde pose com drift.",
    "pill":       "objeto farmaceutico com impressao colorida; defeitos sutis "
                  "de cor/contaminacao proximos ao limiar de deteccao.",
    "screw":      "objeto rigido alongado e fino; alta sensibilidade esperada "
                  "a rotation dado o formato assimetrico da peca.",
    "tile":       "textura ceramica com variacao de cor natural entre amostras; "
                  "regime de textura como carpet/leather/wood.",
    "toothbrush": "objeto rigido pequeno com cerdas (textura fina sobreposta "
                  "a forma rigida); menor conjunto de treino da selecao (60 imgs).",
    "wood":       "textura organica (madeira); veios e nos naturais elevam a "
                  "variancia intra-classe da referencia.",
    "zipper":     "objeto hibrido tecido+metal; combina textura (tecido) e "
                  "estrutura rigida (dentes) na mesma imagem.",
}


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def run(cmd: List[str], log_path: Path = None) -> int:
    """Executa cmd. Se log_path != None, redireciona stdout+stderr para o log
    e tambem ecoa no console."""
    print(f"\n$ {' '.join(cmd)}")
    if log_path is None:
        return subprocess.call(cmd, cwd=ROOT)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.Popen(
            cmd, cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        for line in p.stdout:
            # filtra ruido cosmetico do DriftLens (FDD complexa -> float)
            if "ComplexWarning" in line or "fdd = float" in line:
                continue
            sys.stdout.write(line)
            f.write(line)
        p.wait()
        return p.returncode


def check_data_available(data_root: str, category: str,
                         imgs_per_phase: int = 20) -> bool:
    train_good = Path(data_root) / category / "train" / "good"
    test_good = Path(data_root) / category / "test" / "good"
    if not train_good.is_dir():
        print(f"  [skip] sem diretorio: {train_good}")
        return False
    n_train = sum(1 for _ in train_good.iterdir())
    n_test = sum(1 for _ in test_good.iterdir()) if test_good.is_dir() else 0
    print(f"  [data] {category}: train/good={n_train}  test/good={n_test}")
    if n_train < imgs_per_phase:
        print(f"  [WARN] {category} tem so {n_train} imagens normais; "
              f"esperado >= {imgs_per_phase}. Pulando.")
        return False
    if n_test < imgs_per_phase:
        # Nao bloqueia: simulate_drift gera as fases sinteticamente a partir
        # de train_good. O alerta e so para a fase NORMAL do baseline.
        print(f"  [WARN] {category} tem so {n_test} imagens em test/good; "
              f"esperado >= {imgs_per_phase}. Vou continuar (stream usa "
              f"train/good como base).")
    return True


def move_if_exists(src: Path, dst: Path):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        print(f"  [mv] {src.name} -> {dst}")


# ──────────────────────────────────────────────
# Pipeline por categoria
# ──────────────────────────────────────────────

def run_category(category: str, data_root: str, skip_train: bool = False,
                 skip_test_drift: bool = False, skip_simulate: bool = False):
    print(f"\n{'='*70}\nCategoria: {category}\n{'='*70}")
    if not check_data_available(data_root, category):
        return False

    ckpt_dir = ROOT / "checkpoints" / category
    out_dir = ROOT / "results" / category
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Treino
    if not skip_train or not (ckpt_dir / "detector.pt").exists():
        ok = run(
            [PY, "main.py", "train",
             "--category", category,
             "--data_root", data_root,
             "--save_dir", str(ckpt_dir)],
            log_path=out_dir / f"train_{category}.log",
        )
        if ok != 0:
            print(f"  [ERR] treino falhou para {category} (exit={ok})")
            return False
    else:
        print(f"  [skip] treino (checkpoint ja existe em {ckpt_dir})")

    # 2. test_drift --plot
    if not skip_test_drift:
        run(
            [PY, "experimentos/test_drift.py",
             "--category", category,
             "--data_root", data_root,
             "--plot"],
            log_path=out_dir / f"test_drift_{category}.log",
        )
        move_if_exists(ROOT / "results" / f"drift_test_{category}.png",
                       out_dir / f"drift_test_{category}.png")

    # 3. simulate_drift --plot  (recalibra do zero a partir de train/good;
    #    nao aceita --load_dir, e isso e intencional no script)
    if not skip_simulate:
        run(
            [PY, "experimentos/simulate_drift.py",
             "--category", category,
             "--data_root", data_root,
             "--results_csv", str(out_dir / f"drift_simulation_{category}.csv"),
             "--plot"],
            log_path=out_dir / f"simulate_drift_{category}.log",
        )
        move_if_exists(ROOT / "results" / f"drift_simulation_{category}.png",
                       out_dir / f"drift_simulation_{category}.png")

    # 4. baseline_traditional (river)
    run(
        [PY, "experimentos/baseline_traditional.py",
         "--category", category,
         "--data_root", data_root,
         "--load_dir", str(ckpt_dir),
         "--out_csv", str(out_dir / "baseline_comparison.csv")],
        log_path=out_dir / "baseline_comparison.log",
    )

    # 5. baseline_driftlens (DriftLens oficial)
    run(
        [PY, "experimentos/baseline_driftlens.py",
         "--category", category,
         "--data_root", data_root,
         "--load_dir", str(ckpt_dir),
         "--out_csv", str(out_dir / "baseline_driftlens.csv")],
        log_path=out_dir / "baseline_driftlens.log",
    )

    print(f"\n[done] {category}: artefatos em {out_dir}/")
    return True


# ──────────────────────────────────────────────
# Summary aggregator
# ──────────────────────────────────────────────

def read_driftlens_csv(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_river_csv(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def dl_csv_path(category: str) -> Path:
    return ROOT / "results" / category / "baseline_driftlens.csv"


def discover_tested_categories() -> List[str]:
    """Categorias com results/<cat>/baseline_driftlens.csv presente, em ordem
    alfabetica. Usado para que o summary sempre cubra tudo que ja foi testado,
    independente de quais categorias foram passadas em --categories nesta run."""
    return sorted(
        p.parent.name for p in (ROOT / "results").glob("*/baseline_driftlens.csv")
        if p.parent.name in MVTEC_CATEGORIES
    )


def build_summary(categories: List[str], out_md: Path):
    sections = []

    # Cabecalho
    sections.append("# Avaliacao multi-categoria — MVTec AD\n")
    sections.append(
        "Este documento agrega os resultados da pipeline de deteccao de drift\n"
        "(metodo proposto + baselines de terceiros) em multiplas categorias do\n"
        "MVTec AD, cobrindo objetos rigidos, texturas e objetos naturais (ver\n"
        "justificativa por categoria na secao 1).\n\n"
        "Todos os scripts e detectores sao reutilizados sem modificacao; o unico\n"
        "parametro que varia entre categorias e o limiar de calibracao (percentil\n"
        "99 da distribuicao nula, calculado automaticamente para cada categoria).\n"
    )

    # Selecao das categorias
    sections.append("## 1. Selecao das categorias\n")
    for c in categories:
        sections.append(f"- **{c}** — {JUSTIFY.get(c, '(sem justificativa registrada)')}")
    sections.append("")

    # Protocolo
    sections.append("## 2. Protocolo (identico para todas as categorias)\n")
    sections.append(
        "- Backbone: ResNet-18 (ImageNet, congelada), GAP de layer1‖layer2‖layer3.\n"
        "- 6 tipos de drift sintetico: illumination, blur, noise, rotation,\n"
        "  darkening, combined.\n"
        "- 4 fases por tipo: normal, drift_leve, drift_medio, drift_severo.\n"
        "- 20 imagens por fase (seed=42).\n"
        "- Metrica: `detection_rate` por fase = fracao de imagens em que o detector\n"
        "  dispara.\n"
        "- Limiar: percentil 99 das distancias na referencia (proposto) e na\n"
        "  distribuicao nula de janelas (DriftLens oficial).\n"
        "- Device: CPU.\n"
    )

    # Tabelas por categoria
    sections.append("## 3. Resultados por categoria\n")
    sections.append("Fonte: `results/<categoria>/baseline_driftlens.csv`.\n")

    # Agregadores para a secao 4
    per_cat_avg: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    per_cat_overall: Dict[str, Dict[str, float]] = {}

    for c in categories:
        sections.append(f"\n### 3.{categories.index(c)+1} {c}\n")
        dl_csv = dl_csv_path(c)
        rows = read_driftlens_csv(dl_csv)
        if not rows:
            sections.append(f"_(CSV nao encontrado em {dl_csv.relative_to(ROOT)})_\n")
            continue

        sections.append("| Drift | Fase | Proposto | DriftLens (oficial) |")
        sections.append("|---|---|---:|---:|")
        per_drift: Dict[str, Dict[str, List[float]]] = {}
        sum_prop, sum_dl, n_rows = 0.0, 0.0, 0
        for r in rows:
            dtype = r["drift_type"]
            fase = r["fase"]
            prop = float(r["proposto"])
            dl = float(r["DriftLens"])
            sections.append(f"| {dtype} | {fase} | {prop:.0f}% | {dl:.0f}% |")
            per_drift.setdefault(dtype, {"prop": [], "dl": []})
            per_drift[dtype]["prop"].append(prop)
            per_drift[dtype]["dl"].append(dl)
            # exclui fase normal da media de "deteccao"
            if fase != "normal":
                sum_prop += prop
                sum_dl += dl
                n_rows += 1
        per_cat_avg[c] = per_drift
        per_cat_overall[c] = {
            "prop_mean_drift": sum_prop / max(n_rows, 1),
            "dl_mean_drift":   sum_dl   / max(n_rows, 1),
        }

    # Agregado por categoria
    sections.append("\n## 4. Resumo agregado por categoria\n")
    sections.append(
        "Media de `detection_rate` sobre os 6 tipos de drift × 3 fases "
        "(leve/medio/severo). Fase `normal` excluida (e a taxa de falso positivo).\n"
    )
    sections.append("| Categoria | Proposto (media drift) | DriftLens (media drift) |")
    sections.append("|---|---:|---:|")
    for c in categories:
        if c in per_cat_overall:
            sections.append(
                f"| {c} | {per_cat_overall[c]['prop_mean_drift']:.1f}% | "
                f"{per_cat_overall[c]['dl_mean_drift']:.1f}% |"
            )

    # Falsos positivos
    sections.append("\n### Falsos positivos (fase normal)\n")
    sections.append("| Categoria | Proposto | DriftLens |")
    sections.append("|---|---:|---:|")
    for c in categories:
        if c not in per_cat_avg:
            continue
        # extrai normal de qualquer drift_type (devem ser identicos)
        first_dtype = next(iter(per_cat_avg[c]))
        # nao temos as fases por linha aqui; recalcula direto do CSV
        rows = read_driftlens_csv(dl_csv_path(c))
        normal_prop = [float(r["proposto"]) for r in rows if r["fase"] == "normal"]
        normal_dl   = [float(r["DriftLens"]) for r in rows if r["fase"] == "normal"]
        sections.append(
            f"| {c} | {sum(normal_prop)/len(normal_prop):.1f}% | "
            f"{sum(normal_dl)/len(normal_dl):.1f}% |"
        )

    # Agregado por tipo de drift
    sections.append("\n## 5. Resumo agregado por tipo de drift (media das categorias)\n")
    drift_types = ["illumination", "blur", "noise", "rotation", "darkening", "combined"]
    phases = ["normal", "drift_leve", "drift_medio", "drift_severo"]
    sections.append("| Tipo | Fase | Proposto (media) | DriftLens (media) |")
    sections.append("|---|---|---:|---:|")
    for dtype in drift_types:
        for ph in phases:
            vals_p, vals_d = [], []
            for c in categories:
                for r in read_driftlens_csv(dl_csv_path(c)):
                    if r["drift_type"] == dtype and r["fase"] == ph:
                        vals_p.append(float(r["proposto"]))
                        vals_d.append(float(r["DriftLens"]))
            if vals_p:
                sections.append(
                    f"| {dtype} | {ph} | "
                    f"{sum(vals_p)/len(vals_p):.1f}% | "
                    f"{sum(vals_d)/len(vals_d):.1f}% |"
                )

    # Analise agregada — calculada a partir dos dados, nao narrativa fixa,
    # para continuar correta a medida que mais categorias sao adicionadas.
    sections.append("\n## 6. Analise agregada\n")
    if per_cat_overall:
        n_cat = len(per_cat_overall)
        global_prop = sum(v["prop_mean_drift"] for v in per_cat_overall.values()) / n_cat
        global_dl = sum(v["dl_mean_drift"] for v in per_cat_overall.values()) / n_cat
        best_cat = max(per_cat_overall, key=lambda c: per_cat_overall[c]["prop_mean_drift"])
        worst_cat = min(per_cat_overall, key=lambda c: per_cat_overall[c]["prop_mean_drift"])

        fp_prop_all, fp_dl_all = [], []
        worst_severo: Optional[Tuple[float, str, str]] = None
        for c in categories:
            rows = read_driftlens_csv(dl_csv_path(c))
            normal_prop = [float(r["proposto"]) for r in rows if r["fase"] == "normal"]
            normal_dl = [float(r["DriftLens"]) for r in rows if r["fase"] == "normal"]
            if normal_prop:
                fp_prop_all.append(sum(normal_prop) / len(normal_prop))
                fp_dl_all.append(sum(normal_dl) / len(normal_dl))
            for r in rows:
                if r["fase"] == "drift_severo":
                    rate = float(r["proposto"])
                    if worst_severo is None or rate < worst_severo[0]:
                        worst_severo = (rate, c, r["drift_type"])
        fp_prop_mean = sum(fp_prop_all) / len(fp_prop_all) if fp_prop_all else 0.0
        fp_dl_mean = sum(fp_dl_all) / len(fp_dl_all) if fp_dl_all else 0.0

        sections.append(
            f"- **{n_cat} categorias** cobertas nesta versao do documento.\n"
            f"- **Falsos positivos (fase `normal`)**: media de {fp_prop_mean:.1f}% "
            f"(proposto) vs {fp_dl_mean:.1f}% (DriftLens) — a calibracao por "
            f"percentil 99 mantem o perfil conservador.\n"
            f"- **Sensibilidade media** (drift leve+medio+severo, 6 tipos): "
            f"proposto={global_prop:.1f}%  DriftLens={global_dl:.1f}%.\n"
            f"- **Categoria mais sensivel ao proposto**: {best_cat} "
            f"({per_cat_overall[best_cat]['prop_mean_drift']:.1f}%).\n"
            f"- **Categoria menos sensivel ao proposto**: {worst_cat} "
            f"({per_cat_overall[worst_cat]['prop_mean_drift']:.1f}%).\n"
        )
        if worst_severo is not None:
            rate, cat, dtype = worst_severo
            sections.append(
                f"- **Pior caso individual em `drift_severo`**: {cat} + {dtype} "
                f"({rate:.0f}% de deteccao pelo proposto) — merece inspecao "
                f"manual para distinguir sinal genuinamente fraco (ex.: blur em "
                f"objetos de alta variacao intra-classe) de limitacao do limiar "
                f"calibrado.\n"
            )
        sections.append(
            "\n**Padrao observado**: o DriftLens (janela de 20 imagens) tende a "
            "detectar drift leve mais cedo que o metodo proposto (decisao por "
            "imagem individual), mas os dois convergem para taxas proximas de "
            "100% em drift medio/severo na maioria dos cenarios. O metodo "
            "proposto mantem a vantagem operacional de decidir a cada imagem, "
            "sem esperar o preenchimento de uma janela, e de reportar a camada "
            "responsavel pelo alarme (interpretabilidade por camada).\n"
        )
    else:
        sections.append("_(nenhuma categoria com dados suficientes para analise agregada)_\n")

    # Reproducao
    sections.append("\n## 7. Reproducao\n")
    sections.append("```powershell")
    sections.append("# Roda a bateria completa (test_drift + simulate_drift + baselines)")
    sections.append("# para categorias especificas, reaproveitando checkpoints existentes:")
    sections.append("python experimentos/run_extra_categories.py --categories pill screw tile toothbrush wood zipper --skip_train")
    sections.append("")
    sections.append("# So reconstroi este markdown a partir dos CSVs ja existentes em disco:")
    sections.append("python experimentos/run_extra_categories.py --only_summary")
    sections.append("```\n")
    sections.append(
        "Saidas: `results/<categoria>/{baseline_comparison,baseline_driftlens}.{csv,log}`\n"
        "e `results/<categoria>/drift_{test,simulation}_<categoria>.png`. Este\n"
        "documento agrega automaticamente **todas** as categorias com\n"
        "`results/<categoria>/baseline_driftlens.csv` presente em disco, "
        "independentemente de quais categorias foram passadas em `--categories`\n"
        "na ultima execucao.\n"
    )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(sections), encoding="utf-8")
    print(f"\n[summary] escrito em {out_md}")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+",
                    default=["carpet", "transistor", "hazelnut"])
    ap.add_argument("--data_root", default=DATA_ROOT_DEFAULT)
    ap.add_argument("--skip_train", action="store_true",
                    help="Pula treino se checkpoint ja existir")
    ap.add_argument("--skip_test_drift", action="store_true")
    ap.add_argument("--skip_simulate", action="store_true")
    ap.add_argument("--only_summary", action="store_true",
                    help="Nao roda nada, so reconstroi o markdown")
    args = ap.parse_args()

    if not args.only_summary:
        for c in args.categories:
            run_category(c, args.data_root,
                         skip_train=args.skip_train,
                         skip_test_drift=args.skip_test_drift,
                         skip_simulate=args.skip_simulate)

    # O summary sempre cobre TODAS as categorias ja testadas em disco (nao so
    # as passadas em --categories nesta execucao), para que o markdown va
    # incorporando cada nova categoria sem perder as anteriores.
    summary_cats = discover_tested_categories()
    build_summary(summary_cats, ROOT / "results" / "summary_all_categories.md")


if __name__ == "__main__":
    main()
