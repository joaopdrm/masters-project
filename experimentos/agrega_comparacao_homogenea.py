"""
agrega_comparacao_homogenea.py
------------------------------
Agrega as saidas de eval_comparacao_homogenea.py (MVTec AD e VisA) nas
tabelas usadas na revisao da dissertacao. Nao roda modelos: le apenas os
CSVs por categoria.

Entradas:
  results/<cat>/comparacao_homogenea{,_imagens,_meta}.csv        (MVTec AD)
  results/visa/<cat>/comparacao_homogenea{,_imagens,_meta}.csv   (VisA)

Saidas (results/):
  comparacao_homogenea_categorias.csv     media leve+medio+severo e FP por categoria
  comparacao_homogenea_fases.csv          media por fase e detector
  comparacao_homogenea_tipos.csv          tipo de desvio x fase (proposto W1/W20, DriftLens)
  comparacao_homogenea_latencia.csv       imagens ate o primeiro alarme apos o inicio do desvio
  comparacao_homogenea_especificidade.csv alarme por imagem (reserva/test-good/defeitos) e sonda
  comparacao_homogenea_dominancia.csv     camada dominante na fase severa por categoria x tipo
  comparacao_homogenea_tipo_id.csv        identificacao da natureza por imagem (acuracia e balanceada)
  comparacao_homogenea_resumo.md          tabelas legiveis

Uso:
  python experimentos/agrega_comparacao_homogenea.py
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

MVTEC = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
         "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
VISA = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
        "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
BENCHMARKS = {"mvtec": (MVTEC, Path("results")), "visa": (VISA, Path("results/visa"))}
PHASES = ["normal", "drift_leve", "drift_medio", "drift_severo"]
DRIFT_PHASES = PHASES[1:]
TYPES = ["illumination", "blur", "noise", "rotation", "darkening", "combined"]
MAIN = ["proposto", "proposto_w20", "DriftLens", "MMD", "CUSUM", "DriftLens_simpl"]
LAYERS = ["layer1", "layer2", "layer3"]
NO_ALARM = 60  # 3 fases x 20 imagens: atraso censurado quando nao ha alarme


def read(path: Path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def r1(x):
    return round(float(x), 1)


def load(bench):
    cats, base = BENCHMARKS[bench]
    data = {}
    for c in cats:
        d = base / c
        if not (d / "comparacao_homogenea_meta.csv").exists():
            print(f"[Agrega] {bench}/{c}: sem resultados, ignorada")
            continue
        data[c] = {
            "fases": read(d / "comparacao_homogenea.csv"),
            "imgs": read(d / "comparacao_homogenea_imagens.csv"),
            "meta": read(d / "comparacao_homogenea_meta.csv")[0],
        }
    return data


def main():
    out = Path("results")
    rows_cat, rows_fase, rows_tipo, rows_lat = [], [], [], []
    rows_esp, rows_dom, rows_tid = [], [], []
    md = ["# Comparação homogênea — resumo", ""]

    for bench in BENCHMARKS:
        data = load(bench)
        if not data:
            continue
        cols = [k for k in next(iter(data.values()))["fases"][0] if k not in
                ("drift_type", "fase", "N")]

        # ── por categoria ──
        for c, d in data.items():
            row = {"benchmark": bench, "categoria": c}
            for col in MAIN:
                row[f"{col}_media"] = r1(mean(float(r[col]) for r in d["fases"]
                                              if r["fase"] != "normal"))
                row[f"{col}_fp"] = r1(mean(float(r[col]) for r in d["fases"]
                                           if r["fase"] == "normal"))
            rows_cat.append(row)

        # ── por fase ──
        for ph in PHASES:
            row = {"benchmark": bench, "fase": ph}
            for col in cols:
                row[col] = r1(mean(float(r[col]) for d in data.values()
                                   for r in d["fases"] if r["fase"] == ph))
            rows_fase.append(row)

        # ── por tipo x fase ──
        for t in TYPES:
            for ph in PHASES:
                row = {"benchmark": bench, "drift_type": t, "fase": ph}
                for col in ["proposto", "proposto_w20", "DriftLens"]:
                    row[col] = r1(mean(float(r[col]) for d in data.values()
                                       for r in d["fases"]
                                       if r["drift_type"] == t and r["fase"] == ph))
                rows_tipo.append(row)

        # ── latencia: imagens ate o 1o alarme a partir da 1a imagem leve ──
        lat = defaultdict(list)
        for d in data.values():
            for t in TYPES:
                seq = [r for r in d["imgs"] if r["drift_type"] == t and r["fase"] != "normal"]
                for col in MAIN:
                    first = next((i for i, r in enumerate(seq) if r[col] == "1"), NO_ALARM)
                    lat[col].append(first)
        rows_lat.append({"benchmark": bench, **{f"{col}_media": r1(mean(v))
                                                for col, v in lat.items()},
                         **{f"{col}_sem_alarme_pct": r1(100 * sum(x == NO_ALARM for x in v) / len(v))
                            for col, v in lat.items()}})

        # ── especificidade por imagem e sonda ──
        for c, d in data.items():
            m = d["meta"]
            rows_esp.append({
                "benchmark": bench, "categoria": c,
                "n_referencia": m["n_referencia"], "n_reserva": m["n_reserva"],
                "n_test_good": m["n_test_good"], "n_defeitos": m["n_defeitos"],
                "alarme_w1_reserva_pct": m["alarme_w1_reserva_pct"],
                "alarme_w1_test_good_pct": m["alarme_w1_test_good_pct"],
                "alarme_w1_defeitos_pct": m["alarme_w1_defeitos_pct"],
                **{k: m.get(f"sonda_{k}", "") for k in
                   ["proposto_w20", "DriftLens", "MMD", "DriftLens_simpl"]},
                "p99_layer1": m["p99_layer1"], "p99_layer2": m["p99_layer2"],
                "p99_layer3": m["p99_layer3"], "limiar_combinado": m["limiar_combinado"],
            })

        # ── dominancia (media da fase severa / p99), como analise_camadas.py ──
        consist = []
        for c, d in data.items():
            p99 = {l: float(d["meta"][f"p99_{l}"]) for l in LAYERS}
            for t in TYPES:
                sev = [r for r in d["imgs"] if r["drift_type"] == t and r["fase"] == "drift_severo"]
                ratio = {l: mean(float(r[f"d_{l}"]) for r in sev) / p99[l] for l in LAYERS}
                dom = max(ratio, key=ratio.get)
                cnt = Counter(r["dominante"] for r in sev)
                consist.append(max(cnt.values()) / len(sev))
                rows_dom.append({"benchmark": bench, "categoria": c, "drift_type": t,
                                 "dominante_severo": dom,
                                 **{f"razao_{l}": round(ratio[l], 3) for l in LAYERS}})

        # ── identificacao da natureza por imagem ──
        for ph in DRIFT_PHASES:
            ok = {"foto": [0, 0], "rot": [0, 0]}
            for d in data.values():
                for r in d["imgs"]:
                    if r["fase"] != ph:
                        continue
                    k = "rot" if r["drift_type"] == "rotation" else "foto"
                    pred_rot = r["dominante"] != "layer1"
                    ok[k][0] += int(pred_rot == (k == "rot"))
                    ok[k][1] += 1
            af = 100 * ok["foto"][0] / ok["foto"][1]
            ar = 100 * ok["rot"][0] / ok["rot"][1]
            n = ok["foto"][1] + ok["rot"][1]
            rows_tid.append({"benchmark": bench, "fase": ph, "acc_fotometrico": r1(af),
                             "acc_rotation": r1(ar),
                             "acc_geral": r1(100 * (ok["foto"][0] + ok["rot"][0]) / n),
                             "acc_balanceada": r1((af + ar) / 2),
                             "acc_trivial_fotometrico": r1(100 * ok["foto"][1] / n),
                             "n_imgs": n,
                             "consistencia_severo": r1(100 * mean(consist))})

        # ── resumo legivel ──
        dom_b = [r for r in rows_dom if r["benchmark"] == bench]
        foto = Counter(r["dominante_severo"] for r in dom_b if r["drift_type"] != "rotation")
        rot = Counter(r["dominante_severo"] for r in dom_b if r["drift_type"] == "rotation")
        md += [f"## {bench} ({len(data)} categorias)", "",
               "| fase | " + " | ".join(cols) + " |",
               "|---|" + "---:|" * len(cols)]
        for r in (x for x in rows_fase if x["benchmark"] == bench):
            md.append(f"| {r['fase']} | " + " | ".join(str(r[c]) for c in cols) + " |")
        md += ["", f"Dominância severa: fotométricos {dict(foto)}; rotation {dict(rot)}", ""]
        md += ["| fase | foto | rot | geral | balanceada | trivial |", "|---|---:|---:|---:|---:|---:|"]
        for r in (x for x in rows_tid if x["benchmark"] == bench):
            md.append(f"| {r['fase']} | {r['acc_fotometrico']} | {r['acc_rotation']} | "
                      f"{r['acc_geral']} | {r['acc_balanceada']} | {r['acc_trivial_fotometrico']} |")
        md += ["", f"Latência: {rows_lat[-1]}", ""]
        print(f"[Agrega] {bench}: {len(data)} categorias")

    write(out / "comparacao_homogenea_categorias.csv", rows_cat)
    write(out / "comparacao_homogenea_fases.csv", rows_fase)
    write(out / "comparacao_homogenea_tipos.csv", rows_tipo)
    write(out / "comparacao_homogenea_latencia.csv", rows_lat)
    write(out / "comparacao_homogenea_especificidade.csv", rows_esp)
    write(out / "comparacao_homogenea_dominancia.csv", rows_dom)
    write(out / "comparacao_homogenea_tipo_id.csv", rows_tid)
    (out / "comparacao_homogenea_resumo.md").write_text("\n".join(md), encoding="utf-8")
    print("[Agrega] CSVs e resumo em results/comparacao_homogenea_*")


if __name__ == "__main__":
    main()
