"""Evaluate a YOLO detector on frozen (hash-locked) test sets and write scorecard.json.

Plan v2 section 6/7, ADR D3/D6. Two subcommands:

  lock  Freeze a split into eval/locks/<name>.lock (SHA-256 of every image + label).
        backend/.venv-linux/bin/python eval/run_eval.py lock --name test_cross_v1 \
            --data <dataset.yaml> --split test [--exclusions data/quarantine/.../exclusions.json]

  run   Verify locks, predict once per image, compute metrics with 95% bootstrap CIs.
        backend/.venv-linux/bin/python eval/run_eval.py run \
            --model models/registry/detector/v1.0 --lock eval/locks/test_cross_v1.lock

Refuses to run when a locked file is missing/changed, the model hash does not match
its registry sha256.txt, or the model class names differ from the lock taxonomy.
mAP uses predictions from Ultralytics `val` on the locked files (standard protocol) and
our own AP code (greedy IoU matching, 101-point AP) so whole images can be bootstrapped;
the Ultralytics number is stored next to it as a reference. Operating-point precision/
recall, FP per negative image and latency use `predict` at --op-conf, like the backend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCK_DIR = ROOT / "eval/locks"
SCORE_DIR = ROOT / "eval/scorecards"
IOUS = np.linspace(0.5, 0.95, 10)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# ADR D18: v7 adds two classes after the 9 locked ones; on 9-class locks they are scored as other_litter.
MERGE = {"styrofoam": "other_litter", "medical": "other_litter"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


# ----------------------------------------------------------------------------- lock
def make_lock(args) -> int:
    import yaml

    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    base = Path(cfg.get("path", ""))
    if not base.is_absolute() or not base.exists():  # e.g. a Windows path from the old machine
        base = args.data.resolve().parent
    names = cfg["names"]
    names = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
    image_dir = base / cfg[args.split]
    excluded = set()
    if args.exclusions:
        excluded = set(json.loads(args.exclusions.read_text(encoding="utf-8"))["excluded_sha256"])
    items, skipped = [], 0
    for image in sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMG_EXT):
        digest = sha256(image)
        if digest in excluded:
            skipped += 1
            continue
        label = Path(str(image.parent).replace("/images", "/labels", 1)) / (image.stem + ".txt")
        items.append({"image": rel(image), "image_sha256": digest,
                      "label": rel(label) if label.exists() else None,
                      "label_sha256": sha256(label) if label.exists() else None})
    if not items:
        raise SystemExit(f"No images under {image_dir}")
    body = {"name": args.name, "names": names, "source_data": rel(args.data), "split": args.split,
            "exclusions": rel(args.exclusions) if args.exclusions else None, "excluded": skipped,
            "items": items}
    body["lock_sha256"] = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    body["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    out = LOCK_DIR / f"{args.name}.lock"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; a frozen set is never edited — create a new version (plan 5.5).")
    out.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    print(f"{rel(out)}: {len(items)} images, excluded {skipped}, lock_sha256 {body['lock_sha256'][:16]}")
    return 0


def verify_lock(path: Path) -> dict:
    lock = json.loads(path.read_text(encoding="utf-8"))
    if hashlib.sha256(json.dumps(lock["items"], sort_keys=True).encode()).hexdigest() != lock["lock_sha256"]:
        raise SystemExit(f"{path.name}: item list edited after locking")
    bad = []
    for item in lock["items"]:
        for key in ("image", "label"):
            if item[key] is None:
                continue
            p = ROOT / item[key]
            if not p.is_file() or sha256(p) != item[f"{key}_sha256"]:
                bad.append(item[key])
    if bad:
        raise SystemExit(f"{path.name}: {len(bad)} locked files missing or changed, e.g. {bad[:3]}")
    return lock


# ----------------------------------------------------------------------------- metrics
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(pred_box, pred_cls, gt_box, gt_cls) -> np.ndarray:
    """Ultralytics match_predictions: greedy one-to-one by IoU, same class, per threshold."""
    correct = np.zeros((len(pred_cls), len(IOUS)), dtype=bool)
    if not len(pred_cls) or not len(gt_cls):
        return correct
    iou = box_iou(gt_box, pred_box) * (gt_cls[:, None] == pred_cls[None, :])
    for t, thr in enumerate(IOUS):
        gi, pi = np.nonzero(iou >= thr)
        if not len(gi):
            continue
        pairs = np.stack([gi, pi, iou[gi, pi]], 1)
        pairs = pairs[pairs[:, 2].argsort()[::-1]]
        pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
        pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
        correct[pairs[:, 1].astype(int), t] = True
    return correct


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(np.concatenate(([1.0], precision, [0.0])))))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def ap_per_class(tp, conf, pred_cls, gt_cls, nc):
    """Returns ap[nc,10] (nan for classes without GT)."""
    order = np.argsort(-conf)
    tp, conf, pred_cls = tp[order], conf[order], pred_cls[order]
    ap = np.full((nc, len(IOUS)), np.nan)
    for c in range(nc):
        n_gt = int((gt_cls == c).sum())
        if n_gt == 0:
            continue
        sel = pred_cls == c
        if not sel.any():
            ap[c] = 0.0
            continue
        tpc = np.cumsum(tp[sel], 0)
        fpc = np.cumsum(1 - tp[sel], 0)
        rec, prec = tpc / n_gt, tpc / (tpc + fpc)
        ap[c] = [compute_ap(rec[:, j], prec[:, j]) for j in range(len(IOUS))]
    return ap


def summarize(images: list[dict], idx: np.ndarray, nc: int, op_conf: float) -> dict:
    cat = lambda key: np.concatenate([images[i][key] for i in idx]) if len(idx) else np.zeros(0)
    tp = np.concatenate([images[i]["tp"] for i in idx]) if len(idx) else np.zeros((0, len(IOUS)))
    ap = ap_per_class(tp, cat("map_conf"), cat("map_cls"), cat("gt_cls"), nc)
    present = ~np.isnan(ap[:, 0])
    return {"map50": float(np.nanmean(ap[:, 0])) if present.any() else None,
            "map50_95": float(np.nanmean(ap.mean(1))) if present.any() else None,
            "ap50": ap[:, 0]}


def operating_point(images, nc, op_conf):
    """Precision/recall per class at IoU 0.5 and a fixed confidence; FP per negative image."""
    tp = np.zeros(nc); fp = np.zeros(nc); n_gt = np.zeros(nc); small_hit = small_n = 0
    neg_fp, neg_n = 0, 0
    for im in images:
        keep = im["conf"] >= op_conf
        correct = match(im["pred_box"][keep], im["pred_cls"][keep], im["gt_box"], im["gt_cls"])[:, 0]
        for c in range(nc):
            sel = im["pred_cls"][keep] == c
            tp[c] += correct[sel].sum(); fp[c] += (~correct[sel]).sum()
            n_gt[c] += (im["gt_cls"] == c).sum()
        if len(im["gt_cls"]):
            # a GT counts as found if some kept prediction of its class has IoU>=0.5
            iou = box_iou(im["gt_box"], im["pred_box"][keep]) if keep.any() else np.zeros((len(im["gt_cls"]), 0))
            same = im["gt_cls"][:, None] == im["pred_cls"][keep][None, :]
            found = ((iou >= 0.5) & same).any(1) if iou.size else np.zeros(len(im["gt_cls"]), bool)
            area = np.prod(im["gt_box"][:, 2:] - im["gt_box"][:, :2], 1)
            small = area < 32 * 32
            small_n += int(small.sum()); small_hit += int(found[small].sum())
        else:
            neg_n += 1; neg_fp += int(keep.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = tp / (tp + fp); recall = tp / n_gt
    return {"conf": op_conf, "precision": precision, "recall": recall, "n_gt": n_gt,
            "small_object_recall": small_hit / small_n if small_n else None, "small_objects": small_n,
            "negative_images": neg_n, "fp_per_negative_image": neg_fp / neg_n if neg_n else None}


def ci(values) -> list | None:
    v = np.array([x for x in values if x is not None and not np.isnan(x)])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v.size else None


def clean(x):
    if isinstance(x, np.ndarray):
        return [clean(v) for v in x.tolist()]
    if isinstance(x, float) and np.isnan(x):
        return None
    return x


# ----------------------------------------------------------------------------- run
def load_model(spec: Path):
    weights = spec / "best.pt" if spec.is_dir() else spec
    digest = sha256(weights)
    registry = weights.parent / "sha256.txt"
    if registry.is_file():
        pinned = {line.split()[1]: line.split()[0] for line in registry.read_text().splitlines() if line.strip()}
        if pinned.get(weights.name) != digest:
            raise SystemExit(f"{weights}: SHA-256 differs from {rel(registry)}")
    return weights, digest


def class_remap(model_names: list[str], lock_names: list[str]) -> np.ndarray:
    """model class id -> lock class id. Same taxonomy, or the lock's classes first plus MERGE-able extras."""
    if model_names[:len(lock_names)] != lock_names or any(n not in MERGE for n in model_names[len(lock_names):]):
        raise SystemExit(f"taxonomy {lock_names} != model classes {model_names}")
    return np.array([lock_names.index(MERGE.get(n, n)) for n in model_names], dtype=int)


def predict(model, lock, args) -> tuple[list[dict], list[float]]:
    images, speed = [], []
    for item in lock["items"]:
        r = model.predict(str(ROOT / item["image"]), imgsz=args.imgsz, conf=0.001, iou=0.7, max_det=300,
                          device=args.device, verbose=False, save=False)[0]
        h, w = r.orig_shape
        gt_cls, gt_box = np.zeros(0, int), np.zeros((0, 4))
        if item["label"] and (ROOT / item["label"]).stat().st_size:  # empty file = negative image
            rows = np.loadtxt(ROOT / item["label"], ndmin=2)
            if rows.size:
                gt_cls = rows[:, 0].astype(int)
                xc, yc, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
                gt_box = np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1)
        pb = r.boxes.xyxy.cpu().numpy(); pc = args.remap[r.boxes.cls.cpu().numpy().astype(int)]; cf = r.boxes.conf.cpu().numpy()
        images.append({"image": item["image"], "pred_box": pb, "pred_cls": pc, "conf": cf,
                       "gt_box": gt_box, "gt_cls": gt_cls})
        speed.append(sum(r.speed.values()))
    return images, speed


def val_predictions(model, lock, images, args) -> dict:
    """Run Ultralytics `val` on the exact locked files (symlinked) and attach its predictions.

    mAP must follow the standard val protocol (it keeps more low-confidence/multi-label
    boxes than `predict`); deployment-style `predict` boxes stay in images[i]["pred_*"]
    for operating-point metrics. Verified 2026-12-01: our AP on val predictions is within
    ~0.004 of Ultralytics (difference = JSON box rounding).
    """
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for sub in ("images/test", "labels/test"):
            (base / sub).mkdir(parents=True)
        for i, item in enumerate(lock["items"]):
            src = ROOT / item["image"]
            (base / "images/test" / f"{i:05d}{src.suffix}").symlink_to(src)
            if item["label"]:
                (base / "labels/test" / f"{i:05d}.txt").symlink_to(ROOT / item["label"])
        (base / "data.yaml").write_text(json.dumps({"path": str(base), "train": "images/test", "val": "images/test",
                                                    "test": "images/test", "names": args.model_names}))
        m = model.val(data=str(base / "data.yaml"), split="test", imgsz=args.imgsz, batch=16, device=args.device,
                      plots=False, verbose=False, save_json=True, workers=0, project=tmp, name="val")
        preds = json.loads((Path(m.save_dir) / "predictions.json").read_text())
    by_image: dict[int, list] = {}
    for p in preds:  # image_id = int(stem); category_id = class + 1 for non-COCO data
        by_image.setdefault(int(p["image_id"]), []).append(p)
    for i, im in enumerate(images):
        ps = by_image.get(i, [])
        box = np.array([[x, y, x + w, y + h] for x, y, w, h in (p["bbox"] for p in ps)]).reshape(-1, 4)
        cls = args.remap[np.array([p["category_id"] - 1 for p in ps], dtype=int)]
        im["map_box"], im["map_cls"], im["map_conf"] = box, cls, np.array([p["score"] for p in ps])
        im["tp"] = match(box, cls, im["gt_box"], im["gt_cls"])
    return {"map50": float(m.box.map50), "map50_95": float(m.box.map)}


def run(args) -> int:
    from ultralytics import YOLO, __version__ as ul_version
    import torch

    weights, digest = load_model(args.model)
    locks = [(p, verify_lock(p)) for p in args.lock]
    model = YOLO(str(weights))
    names = [model.names[i] for i in range(len(model.names))]
    remaps = {path: class_remap(names, lock["names"]) for path, lock in locks}
    args.model_names = names
    rng = np.random.default_rng(args.seed)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    except Exception:
        commit, dirty = None, None
    card = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": {"weights": rel(weights), "sha256": digest, "names": names,
                      "merged_into_lock_classes": {n: MERGE[n] for n in names if n in MERGE}},
            "config": {"imgsz": args.imgsz, "device": str(args.device), "pred_conf": 0.001, "nms_iou": 0.7,
                       "operating_conf": args.op_conf, "bootstrap": args.bootstrap, "seed": args.seed,
                       "ap": "101-point, greedy one-to-one IoU matching (Ultralytics recipe)"},
            "environment": {"python": platform.python_version(), "torch": torch.__version__,
                            "ultralytics": ul_version,
                            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
            "code": {"git_commit": commit, "working_tree_dirty": dirty}, "test_sets": {}}
    for path, lock in locks:
        args.remap, names, nc = remaps[path], lock["names"], len(lock["names"])
        images, speed = predict(model, lock, args)
        reference = val_predictions(model, lock, images, args)
        n = len(images)
        point = summarize(images, np.arange(n), nc, args.op_conf)
        boots = [summarize(images, rng.integers(0, n, n), nc, args.op_conf) for _ in range(args.bootstrap)]
        op = operating_point(images, nc, args.op_conf)
        res = {"lock": rel(path), "lock_sha256": lock["lock_sha256"], "images": n,
               "objects": int(sum(len(i["gt_cls"]) for i in images)),
               "map50": point["map50"], "map50_ci95": ci(b["map50"] for b in boots),
               "map50_95": point["map50_95"], "map50_95_ci95": ci(b["map50_95"] for b in boots),
               "per_class": {names[c]: {"gt": int(op["n_gt"][c]), "ap50": clean(float(point["ap50"][c])),
                                        "ap50_ci95": ci(b["ap50"][c] for b in boots),
                                        f"precision@{args.op_conf}": clean(float(op["precision"][c])),
                                        f"recall@{args.op_conf}": clean(float(op["recall"][c]))}
                             for c in range(nc)},
               "small_object_recall": op["small_object_recall"], "small_objects": op["small_objects"],
               "negative_images": op["negative_images"], "fp_per_negative_image": op["fp_per_negative_image"],
               "model_ms_per_image": {"p50": float(np.percentile(speed, 50)), "p95": float(np.percentile(speed, 95)),
                                      "scope": "Ultralytics preprocess+inference+postprocess, batch 1, excludes disk read"}}
        res["ultralytics_val_reference"] = reference
        if (args.remap != np.arange(len(args.remap))).any():
            reference["note"] = "Ultralytics val scores the model's own classes (not merged); our numbers merge MERGE classes"
        card["test_sets"][lock["name"]] = res
        fmt = lambda v, c: "—" if v is None else f"{v:.4f} [{c[0]:.4f}, {c[1]:.4f}]" if c else f"{v:.4f}"
        print(f"{lock['name']}: {n} img, {res['objects']} obj | mAP50 {fmt(res['map50'], res['map50_ci95'])} "
              f"| mAP50-95 {fmt(res['map50_95'], res['map50_95_ci95'])} "
              f"| ultralytics val mAP50 {reference['map50']:.4f} | FP/neg img {res['fp_per_negative_image']}")
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    out = args.out or SCORE_DIR / f"scorecard_{weights.parent.name}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"scorecard: {rel(out)}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    lk = sub.add_parser("lock")
    lk.add_argument("--name", required=True)
    lk.add_argument("--data", type=Path, required=True)
    lk.add_argument("--split", default="test")
    lk.add_argument("--exclusions", type=Path)
    lk.add_argument("--force", action="store_true", help="overwrite (never for a published v1 set)")
    rn = sub.add_parser("run")
    rn.add_argument("--model", type=Path, required=True, help="registry dir or .pt")
    rn.add_argument("--lock", type=Path, nargs="+", required=True)
    rn.add_argument("--device", default="0")
    rn.add_argument("--imgsz", type=int, default=640)
    rn.add_argument("--op-conf", type=float, default=0.25)
    rn.add_argument("--bootstrap", type=int, default=1000)
    rn.add_argument("--seed", type=int, default=0)
    rn.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    return make_lock(args) if args.cmd == "lock" else run(args)


if __name__ == "__main__":
    sys.exit(main())
