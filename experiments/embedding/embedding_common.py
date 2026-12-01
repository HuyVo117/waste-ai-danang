"""Shared helpers for the embedding-gallery PoC (battery task).

Leakage policy (enforced, not advisory):
- Gallery = ``train`` split only. ``val`` selects the threshold, ``test`` reports.
- ``exclusions.json`` (license quarantine) is mandatory and applied to every split.
- No SHA-256, no non-null ``physical_object_id`` and no near-duplicate (dHash
  Hamming distance <= DHASH_MAX) may be shared between gallery and val/test;
  offending gallery items are dropped and counted, never moved between splits.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
EXCLUSIONS = ROOT / "data/quarantine/license_missing_v1/exclusions.json"
BATTERY_DATASET = ROOT / "data/processed/battery_multisource_v2"
GALLERY_DIR = Path(__file__).resolve().parent / "galleries"
REPORT_DIR = Path(__file__).resolve().parent / "reports"
DHASH_MAX = 4

MODELS = {
    "dinov2-small": "facebook/dinov2-small",
    "siglip-base-384": "google/siglip-base-patch16-384",
}
# Pinned Hub commits: config._commit_hash is None in current transformers, so the
# revision guard in run_poc.py needs an explicit pin to mean anything.
REVISIONS = {
    "dinov2-small": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
    "siglip-base-384": "41aec1c83b32e0a6fca20ad88ba058aa5b5ea394",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def dhash64(image: Image.Image) -> int:
    pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def load_exclusions() -> tuple[set[str], str]:
    if not EXCLUSIONS.exists():
        raise SystemExit(f"Missing {EXCLUSIONS}. Run scripts/quarantine_missing_license.py --apply first.")
    data = json.loads(EXCLUSIONS.read_text(encoding="utf-8"))
    return set(data["excluded_sha256"]), sha256_file(EXCLUSIONS)


def load_battery_records(verify_hash: bool = True) -> tuple[dict[str, list[dict]], dict]:
    """Return records per split after exclusions and leakage filtering, plus an audit dict."""
    excluded, exclusions_sha = load_exclusions()
    manifest_path = BATTERY_DATASET / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = {"dataset": str(BATTERY_DATASET.relative_to(ROOT)),
             "manifest_sha256": sha256_file(manifest_path),
             "exclusions_sha256": exclusions_sha, "excluded_by_license": 0,
             "hash_mismatch": 0, "dropped_gallery_sha_overlap": 0,
             "dropped_gallery_object_overlap": 0, "dropped_gallery_near_duplicate": 0,
             "dhash_max": DHASH_MAX}
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for record in manifest:
        if record["sha256"] in excluded:
            audit["excluded_by_license"] += 1
            continue
        path = BATTERY_DATASET / record["image_file"]
        if verify_hash and sha256_file(path) != record["sha256"]:
            audit["hash_mismatch"] += 1
            continue
        record = {**record, "path": path, "dhash64": dhash64(load_image(path))}
        splits[record["split"]].append(record)
    if audit["hash_mismatch"]:
        raise SystemExit(f"{audit['hash_mismatch']} files do not match manifest SHA-256; aborting.")

    held = splits["val"] + splits["test"]
    held_sha = {r["sha256"] for r in held}
    held_objects = {r["physical_object_id"] for r in held if r.get("physical_object_id")}
    held_hashes = np.array([r["dhash64"] for r in held], dtype=np.uint64)
    kept = []
    for record in splits["train"]:
        if record["sha256"] in held_sha:
            audit["dropped_gallery_sha_overlap"] += 1
            continue
        if record.get("physical_object_id") and record["physical_object_id"] in held_objects:
            audit["dropped_gallery_object_overlap"] += 1
            continue
        xor = np.bitwise_xor(held_hashes, np.uint64(record["dhash64"]))
        distance = np.unpackbits(xor.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        if distance.size and int(distance.min()) <= DHASH_MAX:
            audit["dropped_gallery_near_duplicate"] += 1
            continue
        kept.append(record)
    splits["train"] = kept
    audit["counts"] = {s: {lab: sum(r["label"] == lab for r in rs) for lab in ("battery", "not_battery")}
                       for s, rs in splits.items()}
    return splits, audit


class Embedder:
    def __init__(self, name: str, device: str):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.name = name
        self.repo = MODELS[name]
        self.device = device
        self.revision = REVISIONS[name]
        self.processor = AutoImageProcessor.from_pretrained(self.repo, revision=self.revision)
        self.model = AutoModel.from_pretrained(self.repo, revision=self.revision).to(device).eval()
        self.is_siglip = "siglip" in self.repo

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        torch = self.torch
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            if self.is_siglip:
                output = self.model.get_image_features(pixel_values=inputs["pixel_values"])
                features = output if isinstance(output, torch.Tensor) else output.pooler_output
            else:
                features = self.model(pixel_values=inputs["pixel_values"]).pooler_output
            features = torch.nn.functional.normalize(features.float(), dim=-1)
        return features.cpu().numpy()

    def embed_records(self, records: list[dict], batch_size: int = 32) -> np.ndarray:
        chunks = []
        for start in range(0, len(records), batch_size):
            chunks.append(self([load_image(r["path"]) for r in records[start:start + batch_size]]))
        return np.concatenate(chunks) if chunks else np.zeros((0, 1), dtype=np.float32)

    def sync(self) -> None:
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False (driver not loaded?).")
    return requested


def gallery_path(task: str, model: str) -> Path:
    return GALLERY_DIR / f"{task}_{model}.npz"


def now() -> float:
    return time.perf_counter()
