"""
main.py
-------
Entry point for the Edge AI anomaly detection + drift adaptation system.

Supports two modes:
  train  — fit PaDiM + reference distribution on a "good" training directory
  infer  — run streaming inference on a test directory

Example usage:
  # Train on bottle category
  python main.py train \
      --category bottle \
      --data_root data/mvtec_anomaly_detection \
      --save_dir checkpoints/bottle

  # Infer on test images
  python main.py infer \
      --category bottle \
      --data_root data/mvtec_anomaly_detection \
      --load_dir checkpoints/bottle \
      --results_csv results/bottle_results.csv

  # Train + Infer in one shot
  python main.py run \
      --category bottle \
      --data_root data/mvtec_anomaly_detection \
      --save_dir checkpoints/bottle \
      --results_csv results/bottle_results.csv
"""

import argparse
import csv
import os
from pathlib import Path

import torch

from padim_drift.inference_pipeline import InferencePipeline


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def collect_images(directory: str) -> list:
    """Recursively collect image paths from a directory."""
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    paths = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            if Path(f).suffix.lower() in exts:
                paths.append(os.path.join(root, f))
    return paths


def write_csv(results, csv_path: str):
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "anomaly_score", "drift_distance", "drift_detected", "adapted"])
        for r in results:
            writer.writerow([
                Path(r.image_path).name,
                f"{r.anomaly_score:.4f}",
                f"{r.drift_distance:.4f}",
                r.drift_detected,
                r.adapted,
            ])
    print(f"[main] Results saved → {csv_path}")


# ──────────────────────────────────────────────
# Sub-commands
# ──────────────────────────────────────────────

def cmd_train(args):
    """Train PaDiM + drift detector on normal training samples."""
    train_dir = os.path.join(args.data_root, args.category, "train", "good")
    assert os.path.isdir(train_dir), f"Training dir not found: {train_dir}"

    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    print(f"[main] Device: {device}")

    pipeline = InferencePipeline.build(
        backbone=args.backbone,
        img_size=args.img_size,
        output_size=(args.feat_size, args.feat_size),
        reduce_dim=args.reduce_dim,
        proj_dim=args.proj_dim,
        window_size=args.window_size,
        adapt_every=args.adapt_every,
        device=device,
    )

    pipeline.train(train_dir, verbose=True)
    pipeline.save(args.save_dir)


def cmd_infer(args):
    """Run streaming inference on a test directory."""
    test_dir = os.path.join(args.data_root, args.category, "test")
    assert os.path.isdir(test_dir), f"Test dir not found: {test_dir}"

    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    print(f"[main] Device: {device}")

    pipeline = InferencePipeline.build(
        backbone=args.backbone,
        img_size=args.img_size,
        output_size=(args.feat_size, args.feat_size),
        reduce_dim=args.reduce_dim,
        proj_dim=args.proj_dim,
        window_size=args.window_size,
        adapt_every=args.adapt_every,
        device=device,
        model_dir=args.load_dir,
    )

    image_paths = collect_images(test_dir)
    print(f"[main] Running inference on {len(image_paths)} test images...")

    results = pipeline.infer_batch(image_paths, verbose=True)

    if args.results_csv:
        write_csv(results, args.results_csv)

    # Summary
    n_drift = sum(r.drift_detected for r in results)
    n_adapt = sum(r.adapted for r in results)
    mean_score = sum(r.anomaly_score for r in results) / max(len(results), 1)
    print(f"\n[Summary] Images={len(results)}  Drift events={n_drift}  "
          f"Adaptations={n_adapt}  Avg anomaly score={mean_score:.4f}")
    return results


def cmd_run(args):
    """Train + infer in one shot."""
    categories = args.category.split(",")
    for category in categories:
        print(f"\n[main] Running {category}...")
        train_args = argparse.Namespace(
            command="train",
            category=category,
            data_root=args.data_root,
            save_dir=os.path.join("checkpoints", category),
            cuda=getattr(args, "cuda", False),
            backbone=getattr(args, "backbone", "resnet18"),
            img_size=getattr(args, "img_size", 224),
            feat_size=getattr(args, "feat_size", 56),
            reduce_dim=getattr(args, "reduce_dim", 100),
            proj_dim=getattr(args, "proj_dim", 32),
            window_size=getattr(args, "window_size", 30),
            adapt_every=getattr(args, "adapt_every", 10),
        )
        dispatch[train_args.command](train_args)

        infer_args = argparse.Namespace(
            command="infer",
            category=category,
            data_root=args.data_root,
            load_dir=os.path.join("checkpoints", category),
            results_csv=os.path.join("results", category, f"{category}_results.csv"),
            cuda=getattr(args, "cuda", False),
            backbone=getattr(args, "backbone", "resnet18"),
            img_size=getattr(args, "img_size", 224),
            feat_size=getattr(args, "feat_size", 56),
            reduce_dim=getattr(args, "reduce_dim", 100),
            proj_dim=getattr(args, "proj_dim", 32),
            window_size=getattr(args, "window_size", 30),
            adapt_every=getattr(args, "adapt_every", 10),
        )
        dispatch[infer_args.command](infer_args)

# ──────────────────────────────────────────────
# Argument parser
# ──────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--category",    default="bottle", help="MVTec category name")
    parent.add_argument("--data_root",   default="data/mvtec_anomaly_detection")
    parent.add_argument("--backbone",    default="resnet18", choices=["resnet18", "mobilenet_v2"])
    parent.add_argument("--img_size",    type=int, default=224)
    parent.add_argument("--feat_size",   type=int, default=56,
                        help="Spatial size of feature grid (H=W)")
    parent.add_argument("--reduce_dim",  type=int, default=100,
                        help="Random projection dimension for PaDiM covariance")
    parent.add_argument("--proj_dim",    type=int, default=32,
                        help="Random projection dim for drift detector per-layer Gaussians")
    parent.add_argument("--window_size", type=int, default=30,
                        help="Sliding window size for drift detection")
    parent.add_argument("--adapt_every", type=int, default=10,
                        help="Adapt model every N drift detections")
    parent.add_argument("--cuda",        action="store_true", help="Use CUDA if available")

    parser = argparse.ArgumentParser(description="Edge AI Anomaly Detection + Drift Adaptation")
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", parents=[parent])
    p_train.add_argument("--save_dir", default="checkpoints/model")

    # infer
    p_infer = sub.add_parser("infer", parents=[parent])
    p_infer.add_argument("--load_dir",     required=True)
    p_infer.add_argument("--results_csv",  default=None)

    # run (train + infer)
    p_run = sub.add_parser("run", parents=[parent])
    p_run.add_argument("--save_dir",    default=None)
    p_run.add_argument("--results_csv", default=None)

    return parser


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "train": cmd_train,
        "infer": cmd_infer,
        "run":   cmd_run,
    }
    dispatch[args.command](args)
