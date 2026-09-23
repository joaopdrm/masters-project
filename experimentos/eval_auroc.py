"""Compute image-level AUROC from bottle_results.csv by mapping filenames
back to subfolder labels using the same walk order used by main.collect_images."""
import csv, os
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score

TEST_DIR = "data/mvtec_ad/bottle/test"
CSV_PATH = "results/bottle_results.csv"

def collect_images(directory):
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    paths = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            if Path(f).suffix.lower() in exts:
                paths.append(os.path.join(root, f))
    return paths

paths = collect_images(TEST_DIR)
labels = [0 if Path(p).parent.name == "good" else 1 for p in paths]

with open(CSV_PATH) as f:
    rows = list(csv.DictReader(f))
scores = [float(r["anomaly_score"]) for r in rows]
drift  = [float(r["drift_distance"]) for r in rows]

assert len(scores) == len(labels), f"{len(scores)} vs {len(labels)}"

print(f"N images = {len(labels)}  ({sum(labels)} defect / {len(labels)-sum(labels)} good)")
print(f"Image-level AUROC (anomaly_score) = {roc_auc_score(labels, scores):.4f}")
print(f"Image-level AUROC (drift_distance)= {roc_auc_score(labels, drift):.4f}")
print(f"Image-level AP    (anomaly_score) = {average_precision_score(labels, scores):.4f}")
