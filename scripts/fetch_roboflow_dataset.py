"""Download a Roboflow Universe dataset export with provenance, without leaking the API key.

The key is read from ROBOFLOW_API_KEY (environment or repo-root .env). It is never
printed, written to disk or placed in provenance; every error message is scrubbed.

Usage:
  backend/.venv-linux/bin/python scripts/fetch_roboflow_dataset.py \
      --project periysami/medical-waste [--version N] [--format yolov8]
Without --version the latest version is used and recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.roboflow.com"


def load_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY")
    env = ROOT / ".env"
    if not key and env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "ROBOFLOW_API_KEY":
                key = value.strip().strip('"').strip("'")
    if not key:
        raise SystemExit("ROBOFLOW_API_KEY not set (environment or .env)")
    return key


class Scrubbed(Exception):
    pass


def get(url: str, key: str, **kw) -> requests.Response:
    try:
        response = requests.get(url, params={"api_key": key}, timeout=120, **kw)
        response.raise_for_status()
        return response
    except requests.RequestException as exc:  # message may embed the URL with the key
        body = getattr(getattr(exc, "response", None), "text", "") or ""
        raise Scrubbed(f"{exc} | {body[:500]}".replace(key, "***")) from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", required=True, help="workspace/project, e.g. periysami/medical-waste")
    parser.add_argument("--version", type=int)
    parser.add_argument("--format", default="yolov8")
    parser.add_argument("--out", type=Path, default=ROOT / "data/raw/roboflow")
    args = parser.parse_args(argv)
    key = load_key()

    try:
        info = get(f"{API}/{args.project}", key).json()
        project = info.get("project", {})
        versions = sorted(info.get("versions", []), key=lambda v: int(str(v["id"]).rsplit("/", 1)[-1]))
        if not versions:
            raise SystemExit(f"No versions published for {args.project}")
        number = args.version or int(str(versions[-1]["id"]).rsplit("/", 1)[-1])
        version = get(f"{API}/{args.project}/{number}", key).json().get("version", {})
        export = get(f"{API}/{args.project}/{number}/{args.format}", key).json()
        link = export.get("export", {}).get("link")
        if not link:
            raise SystemExit("Export link not returned (format not generated for this version?)")
        dest = args.out / args.project.replace("/", "__") / f"v{number}"
        dest.mkdir(parents=True, exist_ok=True)
        archive = dest / f"{args.format}.zip"
        with requests.get(link, stream=True, timeout=600) as response:  # signed link, no key in it
            response.raise_for_status()
            with archive.open("wb") as handle:
                for chunk in response.iter_content(1 << 20):
                    handle.write(chunk)
    except Scrubbed as exc:
        raise SystemExit(f"Roboflow request failed: {exc}")

    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest / "extracted")
        members = len(zf.namelist())
    provenance = {
        "source": "Roboflow Universe", "project": args.project, "version": number,
        "format": args.format, "project_name": project.get("name"),
        "license_declared": project.get("license"),
        "classes": project.get("classes") or version.get("classes"),
        "images_declared": version.get("images"), "splits_declared": version.get("splits"),
        "archive": archive.name, "archive_sha256": digest, "archive_members": members,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "url": f"https://universe.roboflow.com/{args.project}/dataset/{number}",
    }
    (dest / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: provenance[k] for k in ("project", "version", "license_declared", "classes",
                                                 "images_declared", "archive_sha256")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
