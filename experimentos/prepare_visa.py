"""
prepare_visa.py
---------------
Converte o dataset VisA (Zou et al., ECCV 2022 — amazon-science/spot-diff)
para o layout MVTec AD esperado pelos scripts do projeto:

    <out_root>/<categoria>/train/good/*.jpg
    <out_root>/<categoria>/test/good/*.jpg
    <out_root>/<categoria>/test/bad/*.jpg

Usa o split one-class oficial (split_csv/1cls.csv) do VisA. O numero de
imagens de treino por categoria e limitado (--max_train, padrao 250, seed 42)
para manter o custo de memoria/CPU da referencia identico ao das categorias
MVTec (que tem 200-320 imagens de treino).

Uso:
    python experimentos/prepare_visa.py --visa_root data/VisA_20220922 --out_root data/visa_mvtec
"""
import argparse
import csv
import random
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visa_root", default="data/VisA_20220922")
    ap.add_argument("--out_root", default="data/visa_mvtec")
    ap.add_argument("--max_train", type=int, default=250,
                    help="Maximo de imagens em train/good por categoria (0 = sem limite)")
    args = ap.parse_args()
    random.seed(42)

    visa_root = Path(args.visa_root)
    out_root = Path(args.out_root)
    split_csv = visa_root / "split_csv" / "1cls.csv"
    assert split_csv.exists(), f"Split nao encontrado: {split_csv}"

    # Agrupar linhas do split por (categoria, destino)
    rows_by_dest = {}  # (categoria, 'train/good'|'test/good'|'test/bad') -> [Path]
    with split_csv.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        print(f"[prepare_visa] Colunas do split: {cols}")
        for row in reader:
            obj = row["object"]
            split = row["split"].strip().lower()
            label = row["label"].strip().lower()
            img = visa_root / row["image"]
            if split == "train":
                dest = "train/good"
            elif label == "normal":
                dest = "test/good"
            else:
                dest = "test/bad"
            rows_by_dest.setdefault((obj, dest), []).append(img)

    categories = sorted({obj for obj, _ in rows_by_dest})
    print(f"[prepare_visa] {len(categories)} categorias: {categories}")

    for obj in categories:
        for dest in ("train/good", "test/good", "test/bad"):
            srcs = rows_by_dest.get((obj, dest), [])
            if dest == "train/good" and args.max_train > 0 and len(srcs) > args.max_train:
                srcs = random.sample(srcs, args.max_train)
            out_dir = out_root / obj / dest
            out_dir.mkdir(parents=True, exist_ok=True)
            n_copied = 0
            for src in srcs:
                if not src.exists():
                    print(f"  [WARN] ausente: {src}")
                    continue
                dst = out_dir / f"{src.stem}{src.suffix.lower()}"
                if not dst.exists():
                    shutil.copyfile(src, dst)
                n_copied += 1
            print(f"  [{obj}] {dest}: {n_copied} imagens")

    print(f"[prepare_visa] Concluido -> {out_root}")


if __name__ == "__main__":
    main()
