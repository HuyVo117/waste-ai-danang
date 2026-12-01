#!/usr/bin/env bash
# Back up model artifacts (models/registry) and the original training outputs to
# one or more destinations, then prove each copy restores by re-hashing it there.
#
# Usage (from repo root):
#   scripts/backup_artifacts.sh /run/media/huy/D/waste-ai-backup          # local/external dir
#   scripts/backup_artifacts.sh gdrive:waste-ai                            # rclone remote
#   scripts/backup_artifacts.sh /run/media/huy/D/waste-ai-backup gdrive:waste-ai
#
# Env: OUTPUTS_DIR overrides the original Codex outputs folder to snapshot.
# Exit code is non-zero if any destination fails verification.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REGISTRY="$ROOT/models/registry"
OUTPUTS_DIR="${OUTPUTS_DIR:-$HOME/Documents/Codex/2026-11-09/https-github-com-giabaoqh-ai-waste/outputs}"
STAMP="$(date +%Y%m%d)"

[ $# -ge 1 ] || { echo "usage: $0 <dest> [dest...]" >&2; exit 2; }
[ -d "$REGISTRY" ] || { echo "missing $REGISTRY" >&2; exit 2; }

# One manifest for everything we ship, relative paths, sorted for stable diffs.
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/models" "$STAGE/outputs_snapshot"
cp -a "$REGISTRY" "$STAGE/models/"
[ -d "$OUTPUTS_DIR" ] && cp -a "$OUTPUTS_DIR/." "$STAGE/outputs_snapshot/"
(cd "$STAGE" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
echo "files: $(wc -l < "$STAGE/SHA256SUMS")"

status=0
for dest in "$@"; do
  echo "== $dest"
  if [[ "$dest" == *:* && ! -e "$dest" ]]; then
    command -v rclone >/dev/null || { echo "  rclone not installed"; status=1; continue; }
    rclone copy "$STAGE" "$dest/$STAMP" --checksum
    check="$(mktemp -d)"; rclone copy "$dest/$STAMP" "$check"            # restore test
    (cd "$check" && sha256sum --quiet -c SHA256SUMS) && echo "  restore OK" || { echo "  RESTORE FAILED"; status=1; }
    rm -rf "$check"
  else
    mkdir -p "$dest/$STAMP"
    cp -a "$STAGE/." "$dest/$STAMP/"
    (cd "$dest/$STAMP" && sha256sum --quiet -c SHA256SUMS) && echo "  verify OK" || { echo "  VERIFY FAILED"; status=1; }
  fi
done
exit $status
