"""Stratified sample of the deduplicated medical-waste pool (plan v2: 300 images to review).

Equal count per class (gloves, masks, syringes_needles; 'multiple' excluded), fixed seed,
then interleaved class by class so any prefix is balanced: the first 30 rows hold 10 per
class, matching `propose-local --offset 0 --limit 30`.

Usage: backend/.venv-linux/bin/python scripts/sample_medical_pool.py [--per-class 100 --seed 42]
Writes manifests/medical_train_sample<N>_seed<S>.json (a queue-pool manifest; tracked in Git:
paths + SHA-256 only, no image data).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "data/processed/medical_waste_unique_v1/pool_train.json"
GROUPS = ROOT / "data/processed/medical_waste_unique_v1/groups.json"
CLASSES = ("gloves", "masks", "syringes_needles")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--per-class", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    cls_of = {g["sha256"]: g["class"] for g in json.loads(GROUPS.read_text(encoding="utf-8"))}
    rng = random.Random(args.seed)
    picked = {}
    for cls in CLASSES:
        rows = sorted((r for r in pool if cls_of[r["sha256"]] == cls), key=lambda r: r["sha256"])
        if len(rows) < args.per_class:
            raise SystemExit(f"{cls}: only {len(rows)} unique images")
        picked[cls] = rng.sample(rows, args.per_class)
    sample = []
    for i in range(args.per_class):  # interleave: gloves, masks, syringes_needles, gloves, ...
        for cls in CLASSES:
            sample.append({**picked[cls][i], "sample_class": cls})
    out = ROOT / f"manifests/medical_train_sample{len(sample)}_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sample, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    first30 = [r["sample_class"] for r in sample[:30]]
    print(json.dumps({"output": str(out.relative_to(ROOT)), "images": len(sample),
                      "per_class": {c: sum(r["sample_class"] == c for r in sample) for c in CLASSES},
                      "first_30": {c: first30.count(c) for c in CLASSES}, "seed": args.seed}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
