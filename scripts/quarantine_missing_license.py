"""Quarantine TACO-derived images that have no license reference.

Rule (Task 03A audit, docs/DATASET_AUDIT_TASK03A.md): an image is quarantined
when its source is TACO (``hf_taco`` or ``taco_reserved``) and it carries no
license string (``provenance.license`` for hf_taco, ``source_license`` for
taco_reserved). WaRP (CC0 declared) and Street (MIT declared) are not affected.

The source dataset is never modified. Images and labels are *copied* to the
quarantine folder and ``exclusions.json`` lists them by SHA-256 so that
downstream scripts can filter them out. Dry-run by default; pass ``--apply``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "data/processed/waste_multisource_v3"
DEFAULT_OUT = ROOT / "data/quarantine/license_missing_v1"
TACO_SOURCES = {"hf_taco", "taco_reserved"}
RULE_ID = "taco_missing_license_reference_v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def license_of(record: dict) -> str | None:
    if record.get("source") == "hf_taco":
        value = (record.get("provenance") or {}).get("license")
    else:
        value = record.get("source_license")
    return value.strip() if isinstance(value, str) and value.strip() else None


def select(manifest: list[dict]) -> list[dict]:
    return [r for r in manifest if r.get("source") in TACO_SOURCES and license_of(r) is None]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--expected-count", type=int, default=346,
                        help="abort if the rule selects a different number (0 disables)")
    parser.add_argument("--apply", action="store_true", help="copy files and write exclusions.json")
    args = parser.parse_args(argv)

    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = select(manifest)
    by_split = Counter(r["split"] for r in selected)
    by_source = Counter(r["source"] for r in selected)
    print(f"rule={RULE_ID} selected={len(selected)} by_split={dict(by_split)} by_source={dict(by_source)}")

    if args.expected_count and len(selected) != args.expected_count:
        print(f"ERROR: expected {args.expected_count} images, rule selected {len(selected)}", file=sys.stderr)
        return 2

    entries = []
    for record in selected:
        image = args.dataset / record["image_file"]
        actual = sha256_file(image)
        if actual != record["sha256"]:
            print(f"ERROR: hash mismatch {image}", file=sys.stderr)
            return 3
        entries.append({
            "sha256": record["sha256"],
            "source_sha256": record.get("source_sha256"),
            "image_file": record["image_file"],
            "label_file": record.get("label_file"),
            "split": record["split"],
            "source": record["source"],
            "reason": "missing_license_reference",
        })

    if not args.apply:
        print("dry-run: no files written (use --apply)")
        return 0

    for entry in entries:
        for key in ("image_file", "label_file"):
            if not entry[key]:
                continue
            src = args.dataset / entry[key]
            dst = args.out / entry[key]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not (dst.exists() and sha256_file(dst) == sha256_file(src)):
                shutil.copy2(src, dst)

    report = {
        "rule_id": RULE_ID,
        "rule": "source in {hf_taco, taco_reserved} and no license reference",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": str(args.dataset.relative_to(ROOT)) if args.dataset.is_relative_to(ROOT) else str(args.dataset),
        "dataset_manifest_sha256": sha256_file(manifest_path),
        "count": len(entries),
        "by_split": dict(by_split),
        "by_source": dict(by_source),
        "note": "Source dataset unchanged; files are copies. Filter downstream by sha256.",
        "excluded_sha256": sorted(e["sha256"] for e in entries),
        "entries": entries,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "exclusions.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out / 'exclusions.json'} ({len(entries)} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
