"""Build a reference embedding gallery from the train split only.

Usage:
  experiments/embedding/.venv/bin/python experiments/embedding/build_gallery.py \
      --task battery --model dinov2-small
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

import numpy as np

from embedding_common import (GALLERY_DIR, MODELS, Embedder, gallery_path,
                              load_battery_records, resolve_device)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=["battery", "waste"], required=True)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)

    if args.task == "waste":
        raise SystemExit("--task waste needs YOLO crops from runs/waste_pilot; not implemented yet.")

    splits, audit = load_battery_records()
    device = resolve_device(args.device)
    embedder = Embedder(args.model, device)
    gallery = splits["train"]
    vectors = embedder.embed_records(gallery, args.batch_size)

    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    out = gallery_path(args.task, args.model)
    np.savez_compressed(out, embeddings=vectors.astype(np.float32),
                        labels=np.array([r["label"] for r in gallery]),
                        sha256=np.array([r["sha256"] for r in gallery]),
                        source=np.array([r["source"] for r in gallery]))
    meta = {"task": args.task, "model": args.model, "repo": embedder.repo,
            "revision": embedder.revision, "device": device, "dim": int(vectors.shape[1]),
            "gallery_split": "train", "gallery_size": len(gallery),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "audit": audit}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("model", "revision", "device", "gallery_size", "dim")}))
    print("audit:", json.dumps(audit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
