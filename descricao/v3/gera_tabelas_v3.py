# -*- coding: utf-8 -*-
"""Gera as tabelas da versao 3 da dissertacao (identificacao da natureza do
desvio pela camada dominante), ja no formato final (Markdown, virgula
decimal), associadas aos marcadores {{TABELA_...}} dos capitulos. O build
substitui os marcadores; nenhum numero de tabela e digitado a mao.

Entradas: results/<cat>/comparacao_homogenea_{imagens,meta}.csv (MVTec AD)
          results/visa/<cat>/comparacao_homogenea_{imagens,meta}.csv (VisA)
          results/semantic_drift_homogeneo.csv
          (todos gerados por eval_comparacao_homogenea.py / eval_semantic_drift.py)
Saidas:   descricao/v3/_tabelas_v3.json   (marcador -> Markdown)
          descricao/v3/_tabelas_geradas.md (as mesmas tabelas + numeros de apoio ao texto)

Uso (a partir da raiz do projeto):
    python descricao/v3/gera_tabelas_v3.py
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
PASTA = Path(__file__).resolve().parent
MVTEC = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
         "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
VISA = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
        "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
BENCH = {"mvtec": ("MVTec AD", MVTEC, RES), "visa": ("VisA", VISA, RES / "visa")}
TIPOS = ["illumination", "darkening", "blur", "noise", "combined", "rotation"]
FASES = [("drift_leve", "leve"), ("drift_medio", "médio"), ("drift_severo", "severo")]
CAMADAS = ["layer1", "layer2", "layer3"]
APENDICE_D = ["cable", "capsule", "carpet", "hazelnut", "leather", "metal_nut", "pill",
              "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]


def ler(p):
    with Path(p).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def br(x, casas=1):
    return f"{float(x):.{casas}f}".replace(".", ",")


def tabela(cab, linhas, alinh):
    out = ["| " + " | ".join(cab) + " |", "|" + "|".join(alinh) + "|"]
    out += ["| " + " | ".join(str(c) for c in l) + " |" for l in linhas]
    return "\n".join(out)


def carregar():
    dados = {}
    for b, (_, cats, base) in BENCH.items():
        dados[b] = {c: {"imgs": ler(base / c / "comparacao_homogenea_imagens.csv"),
                        "meta": ler(base / c / "comparacao_homogenea_meta.csv")[0]}
                    for c in cats}
    return dados


def acertos(imgs, fase):
    """(acerto fotometrico %, acerto rotacao %, balanceada %, n) numa fase."""
    sel = [r for r in imgs if r["fase"] == fase]
    f = [r for r in sel if r["drift_type"] != "rotation"]
    g = [r for r in sel if r["drift_type"] == "rotation"]
    af = 100 * sum(r["dominante"] == "layer1" for r in f) / len(f)
    ag = 100 * sum(r["dominante"] != "layer1" for r in g) / len(g)
    ac = 100 * (sum(r["dominante"] == "layer1" for r in f) +
                sum(r["dominante"] != "layer1" for r in g)) / len(sel)
    return af, ag, ac, (af + ag) / 2, len(sel)


def main():
    T, apoio = {}, []
    dados = carregar()

    # Tabela: razao media distancia/p99 por tipo e camada, fase severa
    linhas = []
    for b, (nome, _, _) in BENCH.items():
        rat = defaultdict(list)
        for d in dados[b].values():
            for r in d["imgs"]:
                if r["fase"] == "drift_severo":
                    for l in CAMADAS:
                        rat[(r["drift_type"], l)].append(float(r[f"r_{l}"]))
        for t in TIPOS:
            vals = [mean(rat[(t, l)]) for l in CAMADAS]
            topo = max(vals)
            linhas.append([nome, t] + [f"**{br(v, 2)}**" if v == topo else br(v, 2) for v in vals])
    T["TABELA_RAZOES"] = tabela(["Conjunto", "Tipo", "layer1", "layer2", "layer3"], linhas,
                                ["---", "---", "---:", "---:", "---:"])

    # Tabela: camada dominante por combinacao categoria x tipo, fase severa
    linhas, consist = [], {}
    for b, (nome, _, _) in BENCH.items():
        foto, rot, cons = Counter(), Counter(), []
        for c, d in dados[b].items():
            p99 = {l: float(d["meta"][f"p99_{l}"]) for l in CAMADAS}
            for t in TIPOS:
                sev = [r for r in d["imgs"] if r["drift_type"] == t and r["fase"] == "drift_severo"]
                razao = {l: mean(float(r[f"d_{l}"]) for r in sev) / p99[l] for l in CAMADAS}
                dom = max(razao, key=razao.get)
                (rot if t == "rotation" else foto)[dom] += 1
                cnt = Counter(r["dominante"] for r in sev)
                cons.append(max(cnt.values()) / len(sev))
        consist[b] = 100 * mean(cons)
        for rotulo, cnt in ((f"Fotométricos ({sum(foto.values())})", foto),
                            (f"Rotação ({sum(rot.values())})", rot)):
            n = sum(cnt.values())
            linhas.append([nome, rotulo] + [f"{cnt[l]} ({br(100 * cnt[l] / n)}%)" for l in CAMADAS])
        apoio.append(f"{b}: dominância foto {dict(foto)} rot {dict(rot)}; consistência {br(consist[b])}%")
    T["TABELA_DOM"] = tabela(["Conjunto", "Combinações", "layer1", "layer2", "layer3"], linhas,
                             ["---", "---", "---:", "---:", "---:"])

    # Tabelas: identificacao por imagem, por fase
    for b in BENCH:
        imgs = [r for d in dados[b].values() for r in d["imgs"]]
        linhas = []
        for f, rot in FASES:
            af, ag, ac, bal, n = acertos(imgs, f)
            linhas.append([rot, br(af), br(ag), br(ac), br(bal)])
            apoio.append(f"{b} {rot}: foto {br(af)} rot {br(ag)} acc {br(ac)} bal {br(bal)} n {n}")
        T[f"TABELA_TID_{b.upper()}"] = tabela(
            ["Fase", "Fotométrico", "Rotação", "Acurácia", "Acurácia balanceada"], linhas,
            ["---", "---:", "---:", "---:", "---:"])

    # Tabela: identificacao conforme alguma camada ultrapasse o p99 (r > 1)
    def fora(r):
        return max(float(r[f"r_{l}"]) for l in CAMADAS) > 1.0

    linhas = []
    for b, (nome, _, _) in BENCH.items():
        imgs = [r for d in dados[b].values() for r in d["imgs"]]
        for f, rot_f in FASES:
            fase = [r for r in imgs if r["fase"] == f]
            celulas = []
            for cond in (fora, lambda r: not fora(r)):
                sel = [r for r in fase if cond(r)]
                if not sel:
                    celulas += ["0 (0,0%)", "—"]
                    continue
                fo = [r for r in sel if r["drift_type"] != "rotation"]
                ge = [r for r in sel if r["drift_type"] == "rotation"]
                af = 100 * sum(r["dominante"] == "layer1" for r in fo) / len(fo) if fo else None
                ag = 100 * sum(r["dominante"] != "layer1" for r in ge) / len(ge) if ge else None
                bal = br((af + ag) / 2) if af is not None and ag is not None else "—"
                celulas += [f"{len(sel)} ({br(100 * len(sel) / len(fase))}%)", bal]
                apoio.append(f"{b} {rot_f} {'r>1' if cond is fora else 'r<=1'}: n={len(sel)} foto "
                             f"{br(af) if af is not None else '-'} rot {br(ag) if ag is not None else '-'} "
                             f"(n_rot={len(ge)})")
            linhas.append([nome, rot_f] + celulas)
    T["TABELA_TID_CONDICAO"] = tabela(
        ["Conjunto", "Fase", "Imagens com r > 1", "AB (r > 1)", "Imagens com r ≤ 1", "AB (r ≤ 1)"],
        linhas, ["---", "---", "---:", "---:", "---:", "---:"])

    # Tabelas: identificacao por categoria, fase severa
    for b, (nome, _, _) in BENCH.items():
        res = {c: acertos(d["imgs"], "drift_severo") for c, d in dados[b].items()}
        ordem = sorted(res, key=lambda c: (-res[c][3], c))
        linhas = [[c, br(res[c][0]), br(res[c][1]), br(res[c][3])] for c in ordem]
        linhas.append([f"**Média ({len(res)})**"] +
                      [f"**{br(mean(v[i] for v in res.values()))}**" for i in (0, 1, 3)])
        T[f"TABELA_TID_CAT_{b.upper()}"] = tabela(
            ["Categoria", "Fotométrico", "Rotação", "Acurácia balanceada"], linhas,
            ["---", "---:", "---:", "---:"])
        apoio.append(f"{b}: bal>=80 em {sum(v[3] >= 80 for v in res.values())}/{len(res)}; "
                     f"bal>=97,5 em {sum(v[3] >= 97.5 for v in res.values())}; "
                     f"rotação <=15%: {[c for c in ordem if res[c][1] <= 15]}")

    # Tabela: teste semantico
    rows = ler(RES / "semantic_drift_homogeneo.csv")
    n = sum(int(r["n"]) for r in rows)
    tot = {l: sum(int(r[f"dom_{l}"]) for r in rows) for l in CAMADAS}
    T["TABELA_SEMANTICO"] = tabela(
        ["Camada dominante", "Imagens", "Proporção (%)"],
        [[l, tot[l], br(100 * tot[l] / n)] for l in CAMADAS] + [["**Total**", f"**{n}**", "**100,0**"]],
        ["---", "---:", "---:"])
    pares_l3 = sum(1 for r in rows if int(r["dom_layer3"]) > max(int(r["dom_layer1"]), int(r["dom_layer2"])))
    apoio.append(f"semântico: {len(rows)} pares, {n} imagens, layer3 majoritária em {pares_l3} pares; "
                 "razões médias " + ", ".join(f"{l}={br(mean(float(r[f'ratio_{l}']) for r in rows), 2)}"
                                               for l in CAMADAS))

    # Tabela: grid sob rotacao
    grid = dados["mvtec"]["grid"]
    rot = [r for r in grid["imgs"] if r["drift_type"] == "rotation"]
    fases_todas = [("normal", "normal")] + FASES
    T["TABELA_GRID"] = tabela(
        ["Camada"] + [r for _, r in fases_todas] + ["p99 de referência"],
        [[l] + [br(mean(float(r[f"d_{l}"]) for r in rot if r["fase"] == f), 2) for f, _ in fases_todas] +
         [br(grid["meta"][f"p99_{l}"], 2)] for l in CAMADAS],
        ["---"] + ["---:"] * 5)

    # Apendice A: percentis de referencia
    for b, (nome, cats, _) in BENCH.items():
        T[f"TABELA_P99_{b.upper()}"] = tabela(
            ["Categoria", "layer1", "layer2", "layer3", "Referência", "Reserva"],
            [[c] + [br(dados[b][c]["meta"][f"p99_{l}"], 3) for l in CAMADAS] +
             [dados[b][c]["meta"]["n_referencia"], dados[b][c]["meta"]["n_reserva"]] for c in cats],
            ["---"] + ["---:"] * 5)

    # Apendice D: curvas por categoria
    T["FIGURAS_APENDICE_D"] = "\n\n".join(
        f"![Figura D.{i} — Razão entre a distância e o percentil 99 de referência, por camada, "
        f"ao longo das fases, categoria {c}. Fonte: elaborado pelo autor (2026).]"
        f"(v3/figuras/fig_camadas_{c}.png){{width=15.5cm}}"
        for i, c in enumerate(APENDICE_D, 1))

    (PASTA / "_tabelas_v3.json").write_text(json.dumps(T, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"## {k}\n\n{v}\n" for k, v in T.items() if not k.startswith("FIGURAS")] + ["## APOIO"] + apoio
    (PASTA / "_tabelas_geradas.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[TabelasV3] {len(T)} marcadores -> _tabelas_v3.json; apoio em _tabelas_geradas.md")


if __name__ == "__main__":
    main()
