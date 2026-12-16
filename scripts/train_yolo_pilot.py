"""Run a local bounded YOLO pilot without replacing the production classifier."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import yaml


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "logs/ultralytics_config"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "logs/matplotlib"))
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("COMET_MODE", "DISABLED")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


EVALUATION_DIRS = ("data/vn_selfshot_test", "data/openvocab_test")
EVALUATION_KINDS = ("vn_selfshot_test", "openvocab_test")


def refuse_evaluation_sets(dataset, manifest, root=ROOT):
    """Hand-labelled evaluation sets are never trained on (ADR D10, D12): refuse their folders and any image
    whose SHA-256 is in one of their locks. Re-encoded copies are not caught; the folders are."""
    dataset = Path(dataset).resolve()
    for folder in EVALUATION_DIRS:
        if dataset.is_relative_to((root / folder).resolve()):
            raise SystemExit(f"{folder} is an evaluation set: never used for training")
    protected = {}
    for lock in sorted((root / "eval/locks").glob("*.lock")):
        body = json.loads(lock.read_text(encoding="utf-8"))
        if body.get("kind") in EVALUATION_KINDS:
            protected.update({item["image_sha256"]: body["name"] for item in body["items"]})
    clash = [(item["image_file"], protected[item["sha256"]]) for item in manifest if item.get("sha256") in protected]
    if clash:
        raise SystemExit(f"{len(clash)} training images are in an evaluation set, e.g. {clash[:3]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", choices=["yolo26n.pt", "yolo26s.pt", "yolo11n.pt"], default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--name", required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--imgsz", type=int, choices=[640, 960], default=640)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run from its last.pt (same arguments)")
    parser.add_argument("--report-only", action="store_true",
                        help="training finished but the report step failed: write pilot_summary.json from best.pt")
    args = parser.parse_args()
    from ultralytics import YOLO, settings
    import torch

    settings.update({key: False for key in ("sync", "wandb", "comet", "clearml", "mlflow", "dvc", "tensorboard") if key in settings})
    if not 1 <= args.epochs <= 150:
        raise SystemExit("Epochs must be 1-150")
    # RTX 4050 6 GB at 960 px (16/12): batch 8 = 3.4 GB, 12 = 4.9 GB and 17% faster, 16 = 5.7 GB and slower.
    if args.batch < 1 or args.batch > 12:
        raise SystemExit("Pilot batch must be 1-12")
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        raise SystemExit("Run name must be a single directory name")
    data_path = args.data.resolve()
    dataset = data_path.parent
    audit = json.loads((dataset / "audit.json").read_text(encoding="utf-8"))
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    refuse_evaluation_sets(dataset, manifest)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; pilot will not silently switch to CPU")
    nc = len(yaml.safe_load(data_path.read_text(encoding="utf-8"))["names"])
    for item in manifest:
        if sha256(dataset / item["image_file"]) != item["sha256"]:
            raise SystemExit(f"Image changed since audit: {item['image_file']}")
        for line in (dataset / item["label_file"]).read_text().splitlines():
            values = line.split()
            if len(values) != 5 or not 0 <= int(values[0]) < nc or any(not 0 <= float(v) <= 1 for v in values[1:]):
                raise SystemExit(f"Invalid YOLO label: {item['label_file']}")
    run_dir = ROOT / "runs/waste_pilot" / args.name
    last = run_dir / "weights/last.pt"
    if args.resume and (not last.is_file() or (run_dir / "pilot_summary.json").exists()):
        raise SystemExit(f"Nothing to resume in {run_dir}")
    if args.report_only and (not (run_dir / "weights/best.pt").is_file() or (run_dir / "pilot_summary.json").exists()):
        raise SystemExit(f"Nothing to report in {run_dir}")
    if run_dir.exists() and not (args.resume or args.report_only):
        raise SystemExit(f"Run already exists; choose a fresh name: {run_dir}")
    model_cache = ROOT / "checkpoints/yolo_pretrained"
    model_cache.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_cache / args.model))
    initial_checkpoint_hash = sha256(model_cache / args.model)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if args.report_only:
        pass
    elif args.resume:  # Ultralytics restores data, epochs, optimizer state and RNG from last.pt
        YOLO(str(last)).train(resume=True)
    else:
        model.train(data=str(data_path), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                    device=0, workers=args.workers, amp=True, seed=42, deterministic=True,
                    optimizer="AdamW", lr0=.001, lrf=.01, cos_lr=True,
                    patience=args.patience, close_mosaic=min(3, args.epochs), plots=False,
                    cache=False, project=str(ROOT / "runs/waste_pilot"), name=args.name,
                    exist_ok=False, save=True, val=True, verbose=False)
    train_seconds = time.perf_counter() - started
    if args.resume or args.report_only:  # results.csv "time" restarts at 0 on resume: add up each segment's last value
        times = [float(row["time"]) for row in csv.DictReader((run_dir / "results.csv").open())]
        train_seconds = sum(t for t, nxt in zip(times, times[1:] + [0.0]) if nxt < t)
    best_path = run_dir / "weights/best.pt"
    trained = YOLO(str(best_path))
    # Validation only. The reserved test images remain unopened by this script.
    validation = trained.val(data=str(data_path), split="val", imgsz=args.imgsz,
                             batch=args.batch, device=0, workers=0, plots=False,
                             project=str(run_dir), name="validation", verbose=False)
    per_class = []
    for index, class_id in enumerate(validation.box.ap_class_index):
        p, r, ap50, ap = validation.box.class_result(index)
        per_class.append({"class_id": int(class_id), "class_name": trained.names[int(class_id)],
                          "precision": float(p), "recall": float(r), "mAP50": float(ap50), "mAP50_95": float(ap)})
    # Warm up, then time full model.predict calls on validation inputs only.
    val_paths = [dataset / item["image_file"] for item in manifest if item["split"] == "val"]
    for index in range(5):
        trained.predict(str(val_paths[index % len(val_paths)]), imgsz=args.imgsz, device=0, verbose=False, save=False)
    timings = []
    for index in range(30):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        trained.predict(str(val_paths[index % len(val_paths)]), imgsz=args.imgsz, device=0, verbose=False, save=False)
        torch.cuda.synchronize()
        timings.append((time.perf_counter() - tick) * 1000)
    timings.sort()
    summary = {"run": args.name, "model": args.model, "initial_weights_sha256": initial_checkpoint_hash,
               "best_checkpoint": str(best_path), "best_checkpoint_sha256": sha256(best_path),
               "epochs_requested": args.epochs, "patience": args.patience, "seed": 42, "batch": args.batch, "imgsz": args.imgsz,
               "gpu": torch.cuda.get_device_name(0), "train_seconds": train_seconds,
               "peak_allocated_vram_mib": None if args.report_only else torch.cuda.max_memory_allocated() / 1024**2,
               "validation_metrics": {k: float(v) for k, v in validation.results_dict.items()},
               "per_class": per_class, "dataset": str(data_path), "dataset_yaml_sha256": sha256(data_path),
               "manifest_sha256": sha256(dataset / "manifest.json"), "image_counts": audit["image_counts"],
               "packages": {p: importlib.metadata.version(p) for p in ("ultralytics", "torch", "torchvision", "numpy", "pillow")},
               "python": platform.python_version(),
               "pilot_latency": {"warmup_calls": 5, "timed_calls": 30, "median_ms": timings[len(timings)//2], "p95_ms": timings[int(.95 * (len(timings)-1))], "scope": "batch1 model.predict including file decode, default FP32; diagnostic only, not acceptance benchmark"},
               "test_evaluated": False, "human_review": "pending", "production_model_replaced": False,
               "limitations": audit["limitations"]}
    (run_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    freeze = subprocess.run([os.sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    (run_dir / "environment.txt").write_text(freeze.stdout, encoding="utf-8")
    print("PILOT_COMPLETE " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
