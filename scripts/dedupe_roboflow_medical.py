"""Collapse Roboflow augmented copies of medical-waste images to one image per original (ADR D7).

Roboflow exports every image as <original>_<ext>.rf.<hash>.<ext>; train images appear
several times (augmentations). Grouping:
  1. by (class, original stem), the prefix before `_<ext>.rf.`;
  2. union of groups whose files are near-duplicates: horizontal AND vertical 64-bit dHash
     both <= --dhash-max, under any 90-degree rotation (Roboflow's augmentation), across
     classes and splits, so the same photo uploaded under two names is one group.
     (A horizontal-only dHash merged different vignetted photos in a manual check.)
Groups spanning two classes are kept as class 'multiple' (photos showing e.g. a mask AND
gloves are valid detection images) and counted separately. Class 'medicine' is
excluded (not in taxonomy v2 group `medical`). The representative of a group is the
sharpest copy (variance of Laplacian): augmentations usually blur or recompress.

Outputs (data/ is gitignored): <out>/groups.json, <out>/pool_train.json (input for
`python -m scripts.teacher_student queue-pool`), and a counts-only summary in docs/provenance/.

Usage: backend/.venv-linux/bin/python scripts/dedupe_roboflow_medical.py --version 1
v1 is used: v2 was exported grayscale, which would let a detector learn "gray = medical".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SRC_BASE = ROOT / "data/raw/roboflow/periysami__medical-waste"
OUT = ROOT / "data/processed/medical_waste_unique_v1"
SUMMARY = ROOT / "docs/provenance/medical_waste_unique_v1_summary.json"
NAME = re.compile(r"^(?P<stem>.+)_(?P<ext>jpe?g|png|webp|bmp)\.rf\.[0-9a-f]{32}\.(jpe?g|png)$", re.I)
KEEP = {"gloves": "gloves", "masks": "masks", "syringe": "syringes_needles"}
EXCLUDED = {"medicine"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_gray(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("L")


def bits(mask: np.ndarray) -> int:
    return int("".join("1" if b else "0" for b in mask.flatten()), 2)


def dhashes(gray: Image.Image) -> list[tuple[int, int]]:
    """(horizontal, vertical) dHash for the 4 right-angle rotations."""
    out = []
    for k in range(4):
        g = gray.rotate(90 * k, expand=True) if k else gray
        h = np.asarray(g.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
        v = np.asarray(g.resize((8, 9), Image.Resampling.LANCZOS), dtype=np.int16)
        out.append((bits(h[:, 1:] > h[:, :-1]), bits(v[1:, :] > v[:-1, :])))
    return out


def sharpness(gray: Image.Image) -> float:
    a = np.asarray(gray.resize((256, 256)), dtype=np.float32)
    lap = -4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
    return float(lap.var())


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dhash-max", type=int, default=4)
    p.add_argument("--version", type=int, default=1)
    args = p.parse_args(argv)
    SRC = SRC_BASE / f"v{args.version}"
    provenance = json.loads((SRC / "provenance.json").read_text(encoding="utf-8"))

    files, skipped = [], Counter()
    for split_dir in sorted((SRC / "extracted").iterdir()):
        if not split_dir.is_dir():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            for f in sorted(cls_dir.iterdir()):
                m = NAME.match(f.name)
                if not m:
                    raise SystemExit(f"Unexpected Roboflow file name: {f}")
                if cls_dir.name in EXCLUDED:
                    skipped[cls_dir.name] += 1
                    continue
                if cls_dir.name not in KEEP:
                    raise SystemExit(f"Unknown class folder {cls_dir.name}")
                gray = load_gray(f)
                files.append({"path": f, "split": split_dir.name, "cls": cls_dir.name, "stem": m["stem"],
                              "dhash": dhashes(gray), "sharpness": sharpness(gray)})

    # 1) stem groups; a stem must never span splits (would already be leakage in the source).
    uf = UnionFind(len(files))
    first = {}
    for i, f in enumerate(files):
        key = (f["cls"], f["stem"])
        if key in first:
            uf.union(i, first[key])
        else:
            first[key] = i
    stem_split = defaultdict(set)
    for f in files:
        stem_split[(f["cls"], f["stem"])].add(f["split"])
    stems_in_several_splits = sum(len(s) > 1 for s in stem_split.values())

    # 2) near-duplicate union across everything (different names, same photo).
    rot = np.array([f["dhash"] for f in files], dtype=np.uint64)  # [n, 4 rotations, (h, v)]
    popcount = lambda x: np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)
    near_pairs = 0
    for i in range(len(files)):
        dist = popcount(np.bitwise_xor(rot[i + 1:], rot[i, 0][None, None, :]))  # [m, 4, 2]
        close = (dist <= args.dhash_max).all(-1).any(-1)
        for j in np.nonzero(close)[0] + i + 1:
            if uf.find(i) != uf.find(int(j)):
                near_pairs += 1
                uf.union(i, int(j))

    groups = defaultdict(list)
    for i, f in enumerate(files):
        groups[uf.find(i)].append(f)

    kept, conflicts, cross_split = [], [], 0
    for members in groups.values():
        classes = sorted({m["cls"] for m in members})
        splits = {m["split"] for m in members}
        stems = sorted({m["stem"] for m in members})
        if len(classes) > 1:
            conflicts.append({"stems": stems, "classes": classes, "files": len(members)})
        cross_split += len(splits) > 1
        rep = max(members, key=lambda m: (m["sharpness"], m["path"].name))
        kept.append({"group_id": "+".join(stems)[:120], "class": KEEP[rep["cls"]] if len(classes) == 1 else "multiple",
                     "roboflow_class": "+".join(classes),
                     "stems": stems, "roboflow_splits": sorted(splits),
                     "image": str(rep["path"].relative_to(ROOT)), "sha256": sha256(rep["path"]),
                     "members": [str(m["path"].relative_to(ROOT)) for m in members]})
    kept.sort(key=lambda g: (g["class"], g["group_id"]))

    counts = Counter(g["class"] for g in kept)
    files_per_class = Counter(KEEP[f["cls"]] for f in files)
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {k: provenance[k] for k in ("project", "version", "license_declared", "archive_sha256", "url")},
        "rule": f"group by (class, stem before '_<ext>.rf.'), then union dHash<= {args.dhash_max} across all files; "
                "drop cross-class groups; representative = sharpest copy",
        "files_in": dict(files_per_class), "excluded_classes": dict(skipped),
        "unique_images": dict(counts), "unique_total": sum(counts.values()),
        "stems_in_several_splits": stems_in_several_splits,
        "near_duplicate_merges_across_stems": near_pairs,
        "groups_spanning_roboflow_splits": cross_split,
        "multi_class_groups_kept_as_multiple": len(conflicts), "multi_class_groups": conflicts[:20],
        "note": "Roboflow re-encodes every exported image; the kept copy may itself be augmented. "
                "Clean-background domain: not evidence of outdoor recall (ADR D7).",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "groups.json").write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    pool = [{"image": g["image"], "sha256": g["sha256"], "source": f"roboflow_medical_waste_v{args.version}",
             "license": provenance["license_declared"], "session_id": g["group_id"],
             "provenance": {"roboflow_class": g["roboflow_class"], "roboflow_splits": g["roboflow_splits"],
                            "stems": g["stems"], "copies": len(g["members"])}} for g in kept]
    (OUT / "pool_train.json").write_text(json.dumps(pool, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("files_in", "excluded_classes", "unique_images", "unique_total",
                                              "stems_in_several_splits", "near_duplicate_merges_across_stems",
                                              "groups_spanning_roboflow_splits", "multi_class_groups_kept_as_multiple")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
