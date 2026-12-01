"""Embedding-gallery PoC: kNN and linear probe on frozen features.

Gallery = train (built by build_gallery.py). Threshold chosen on val only
(highest threshold with val recall >= --target-recall). Test is reported once.

Usage:
  experiments/embedding/.venv/bin/python experiments/embedding/run_poc.py \
      --task battery --models dinov2-small siglip-base-384
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

import numpy as np

from embedding_common import (MODELS, REPORT_DIR, Embedder, gallery_path, load_battery_records,
                              load_image, now, resolve_device)

POSITIVE = "battery"


def knn_scores(gallery: np.ndarray, is_pos: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    sims = queries @ gallery.T
    top = np.argpartition(-sims, kth=min(k, sims.shape[1] - 1), axis=1)[:, :k]
    top_sims = np.clip(np.take_along_axis(sims, top, axis=1), 0, None)
    pos = (is_pos[top] * top_sims).sum(axis=1)
    return pos / np.maximum(top_sims.sum(axis=1), 1e-12)


def pick_threshold(scores: np.ndarray, truth: np.ndarray, target_recall: float) -> float:
    positives = np.sort(scores[truth])[::-1]
    if positives.size == 0:
        raise SystemExit("validation has no positives")
    needed = int(np.ceil(target_recall * positives.size))
    return float(positives[needed - 1])


def metrics(scores: np.ndarray, truth: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum()); tn = int((~pred & ~truth).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "fpr": fp / (fp + tn) if fp + tn else None}


def evaluate(name: str, val_s, test_s, val_t, test_t, test_src, target_recall) -> dict:
    threshold = pick_threshold(val_s, val_t, target_recall)
    kaggle = test_src == "kaggle_garbage"
    recybat = test_src == "recybat24_v3"
    return {"scorer": name, "threshold": threshold,
            "val": metrics(val_s, val_t, threshold),
            "test": metrics(test_s, test_t, threshold),
            "test_kaggle": metrics(test_s[kaggle], test_t[kaggle], threshold),
            "test_recybat_positive_only": metrics(test_s[recybat], test_t[recybat], threshold)}


def latency(embedder: Embedder, records: list[dict], gallery: np.ndarray, is_pos: np.ndarray,
            k: int, n: int, warmup: int) -> dict:
    sample = records[: n + warmup]
    times = []
    for i, record in enumerate(sample):
        embedder.sync(); start = now()
        vector = embedder([load_image(record["path"])])
        knn_scores(gallery, is_pos, vector, k)
        embedder.sync(); elapsed = (now() - start) * 1000
        if i >= warmup:
            times.append(elapsed)
    arr = np.array(times)
    return {"n": int(arr.size), "warmup": warmup, "batch": 1,
            "scope": "disk read + decode + preprocess + embed + kNN",
            "p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95))}


def fmt(value) -> str:
    return "—" if value is None else f"{100 * value:.2f}%"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=["battery", "waste"], required=True)
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS), default=sorted(MODELS))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--latency-n", type=int, default=100)
    parser.add_argument("--latency-warmup", type=int, default=10)
    args = parser.parse_args(argv)
    if args.task == "waste":
        raise SystemExit("--task waste needs YOLO crops from runs/waste_pilot; not implemented yet.")

    from sklearn.linear_model import LogisticRegression

    splits, audit = load_battery_records()
    device = resolve_device(args.device)
    val, test = splits["val"], splits["test"]
    val_t = np.array([r["label"] == POSITIVE for r in val])
    test_t = np.array([r["label"] == POSITIVE for r in test])
    test_src = np.array([r["source"] for r in test])
    gallery_sha = None
    results = []
    for model in args.models:
        path = gallery_path(args.task, model)
        meta_path = path.with_suffix(".json")
        if not path.exists():
            raise SystemExit(f"Missing gallery {path}; run build_gallery.py --task {args.task} --model {model}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for key in ("manifest_sha256", "exclusions_sha256"):
            if meta["audit"][key] != audit[key]:
                raise SystemExit(f"Gallery {path.name} was built with a different {key}; rebuild it.")
        data = np.load(path)
        gallery, labels = data["embeddings"], data["labels"]
        gallery_sha = set(data["sha256"].tolist())
        held = {r["sha256"] for r in val + test}
        if gallery_sha & held:
            raise SystemExit("Leakage: gallery shares SHA-256 with val/test")
        is_pos = (labels == POSITIVE).astype(np.float32)

        embedder = Embedder(model, device)
        if embedder.revision != meta["revision"]:
            raise SystemExit(f"Model revision changed ({meta['revision']} -> {embedder.revision}); rebuild gallery.")
        val_e = embedder.embed_records(val)
        test_e = embedder.embed_records(test)

        probe = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
        probe.fit(gallery, labels == POSITIVE)
        scorers = {
            f"knn@{args.k}": (knn_scores(gallery, is_pos, val_e, args.k), knn_scores(gallery, is_pos, test_e, args.k)),
            "linear_probe": (probe.predict_proba(val_e)[:, 1], probe.predict_proba(test_e)[:, 1]),
        }
        lat = latency(embedder, test, gallery, is_pos, args.k, args.latency_n, args.latency_warmup)
        for name, (val_s, test_s) in scorers.items():
            row = evaluate(name, val_s, test_s, val_t, test_t, test_src, args.target_recall)
            results.append({"model": model, "repo": embedder.repo, "revision": embedder.revision,
                            "gallery_size": int(len(labels)), **row, "latency": lat})
        del embedder

    report = {"task": args.task, "device": device,
              "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "threshold_rule": f"highest threshold with val recall >= {args.target_recall}; chosen on val only",
              "audit": audit, "results": results,
              "limitations": ["Development holdout, not an independent external or Da Nang test",
                              "RecyBat test is positive-only: precision/FPR not measurable there",
                              "RecyBat was previously used for v1 diagnosis and v2 development",
                              "Kaggle has no physical object IDs; near-duplicates filtered by dHash only",
                              "Latency measured on this machine only, single process, batch 1"]}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = REPORT_DIR / f"poc_{args.task}_{stamp}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\ndevice={device}  gallery=train  counts={json.dumps(audit['counts'])}")
    print("| model | scorer | thr | test P | test R | Kaggle P | Kaggle R | Kaggle FPR | RecyBat R | p95 ms |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        print(f"| {r['model']} | {r['scorer']} | {r['threshold']:.3f} | {fmt(r['test']['precision'])} | "
              f"{fmt(r['test']['recall'])} | {fmt(r['test_kaggle']['precision'])} | {fmt(r['test_kaggle']['recall'])} | "
              f"{fmt(r['test_kaggle']['fpr'])} | {fmt(r['test_recybat_positive_only']['recall'])} | "
              f"{r['latency']['p95_ms']:.1f} |")
    print(f"\nreport: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
