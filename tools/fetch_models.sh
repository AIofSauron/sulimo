#!/usr/bin/env bash
# Check the model files the live modes need (ml_gsc, v3_gsc) and install them into models/.
#   tools/fetch_models.sh                                     the default: install from the in-repo folder ml_detector_models/ (after a git pull;
#                                                             no network needed). Large probe/timing videos (*.mkv) are release assets: use --url for them
#   tools/fetch_models.sh --from DIR [VERSION]
#   tools/fetch_models.sh --url BASE_URL [VERSION]            e.g. --url https://github.com/AIofSauron/sulimo/releases/download/assets-v1
#   tools/fetch_models.sh --verify-only [VERSION]             check what is installed in models/ against the manifest; changes nothing
#     --from DIR     a local folder containing the downloaded model / probe assets (docs/runbooks/get-the-models.md)
#     --url URL      download manifest assets over HTTPS with curl from BASE_URL/<asset> into a temp dir first (files already installed with matching sha256 are skipped)
#     --verify-only  no download: sha256 of every installed file against the manifest (exit 1 on a missing or different file)
#     VERSION        manifest name, default the newest in tools/models_manifests/ (e.g. models-2026-12-08)
# The manifest (sha256, size, file, install path) is tools/models_manifests/<VERSION>.txt in this clone; git is the trust anchor.
# A row ending in `optional` (obsolete files, kept for comparison) that is absent from the folder is a warning, never a failure.
# Every file is checked before any is installed; a mismatch aborts and installs nothing. A file already installed with the
# right sha256 is left alone. Engines are NOT distributed: each machine builds its own.
set -euo pipefail
usage() { sed -n 2,15p "$0" | sed 's/^# \{0,1\}//'; exit "${1:-2}"; }
VER=""; FROM=""; URL=""; VERIFY=0
while [ $# -gt 0 ]; do
  case $1 in
    --from) FROM=${2:?--from needs a directory}; shift 2;;
    --url) URL=${2:?--url needs a base URL}; shift 2;;
    --verify-only) VERIFY=1; shift;;
    -h|--help) usage 0;;
    -*) echo "unknown option $1" >&2; usage;;
    *) [ -z "$VER" ] || usage; VER=$1; shift;;
  esac
done
[ "$VERIFY" = 0 ] || [ -z "$FROM$URL" ] || { echo "--verify-only takes no --from / --url" >&2; exit 2; }
[ -z "$FROM" ] || [ -z "$URL" ] || { echo "give --from or --url, not both" >&2; exit 2; }
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d /tmp/sulimo_models.XXXXXX); trap 'rm -rf "$TMP"' EXIT
sha() { sha256sum "$1" | cut -d' ' -f1; }
INREPO=0   # the default source is the in-repo folder; the large *.mkv probe/timing videos are release assets, not in git
if [ "$VERIFY" = 0 ] && [ -z "$FROM" ] && [ -z "$URL" ]; then
  [ -d "$ROOT/ml_detector_models" ] || { echo "no $ROOT/ml_detector_models: use --from DIR or --url https://github.com/AIofSauron/sulimo/releases/download/assets-v1" >&2; exit 1; }
  FROM=$ROOT/ml_detector_models; INREPO=1
fi

if [ -z "$VER" ]; then
  VER=$(ls "$ROOT"/tools/models_manifests/*.txt 2>/dev/null | sort | tail -1 | xargs -r basename | sed 's/\.txt$//')
  [ -n "$VER" ] || { echo "no manifest in tools/models_manifests/" >&2; exit 1; }
fi
MAN="$ROOT/tools/models_manifests/$VER.txt"
[ -f "$MAN" ] || { echo "no manifest $MAN" >&2; exit 1; }

if [ "$VERIFY" = 1 ]; then
  echo "manifest: $MAN (verify only: models/ in $ROOT)"
  bad=0
  while read -r want size file dest opt; do
    case $want in ''|'#'*) continue;; esac
    out="$ROOT/$dest"
    if [ ! -f "$out" ]; then
      if [ "${opt:-}" = optional ]; then echo "WARN     $dest: absent (optional: obsolete, kept for comparison)"
      elif [ "${file##*.}" = mkv ]; then echo "WARN     $dest: absent (video, release asset only: tools/fetch_models.sh --url https://github.com/AIofSauron/sulimo/releases/download/assets-v1)"; else echo "MISSING  $dest" >&2; bad=1; fi
      continue
    fi
    if [ "$(sha "$out")" != "$want" ]; then echo "SHA256   $dest: does not match the manifest" >&2; bad=1; continue; fi
    echo "ok       $dest"
  done < "$MAN"
  [ "$bad" = 0 ] || { echo "verify FAILED: re-run tools/fetch_models.sh --from DIR or --url BASE_URL for the files above" >&2; exit 1; }
  echo "verify: every required file matches $VER"
  exit 0
fi

if [ -n "$URL" ]; then
  command -v curl >/dev/null || { echo "curl is not installed: download the release assets in a browser and use --from DIR" >&2; exit 1; }
  mkdir -p "$TMP/dl"
  base_url="${URL%/}"
  while read -r want size file dest opt; do
    case $want in ''|'#'*) continue;; esac
    out="$ROOT/$dest"
    if [ -f "$out" ] && [ ! -L "$out" ] && [ "$(sha "$out")" = "$want" ]; then
      cp "$out" "$TMP/dl/$file"
      continue
    fi
    if [ -d "$ROOT/ml_detector_models" ]; then
      local_copy=$(find "$ROOT/ml_detector_models" -type f -name "$file" 2>/dev/null | head -1 || true)
      if [ -n "$local_copy" ] && [ "$(sha "$local_copy")" = "$want" ]; then
        cp "$local_copy" "$TMP/dl/$file"
        continue
      fi
    fi
    echo "downloading $file from $base_url/$file ..."
    if ! curl -fsSL --retry 3 "$base_url/$file" -o "$TMP/dl/$file"; then
      rm -f "$TMP/dl/$file"
      if [ "${opt:-}" != optional ]; then
        echo "DOWNLOAD FAILED: $base_url/$file" >&2
        exit 1
      fi
    fi
  done < "$MAN"
  SRC=$TMP/dl
else
  [ -d "$FROM" ] || { echo "--from: $FROM is not a directory" >&2; exit 1; }
  SRC=$(cd "$FROM" && pwd)
fi
# a manifest's asset is a file NAME, found anywhere under the folder (ml_main_net/, gsc/, support_not_models/)
locate() { if [ -f "$SRC/$1" ]; then echo "$SRC/$1"; else find "$SRC" -type f -name "$1" 2>/dev/null | head -1; fi; }
echo "manifest: $MAN"

bad=0; novid=0   # pass 1: check everything
while read -r want size file dest opt; do
  case $want in ''|'#'*) continue;; esac
  f=$(locate "$file")
  if [ -z "$f" ] || [ ! -f "$f" ]; then
    if [ "${opt:-}" = optional ]; then echo "WARN     $file: not in the folder (optional: obsolete, kept for comparison); skipped"
    elif [ "$INREPO" = 1 ] && [ "${file##*.}" = mkv ]; then echo "SKIP     $file: video, release asset only"; novid=1
    else echo "MISSING  $file" >&2; bad=1; fi
    continue
  fi
  got_size=$(stat -c %s "$f")
  if [ "$got_size" != "$size" ]; then echo "SIZE     $file: $got_size bytes, manifest $size" >&2; bad=1; continue; fi
  if [ "$(sha "$f")" != "$want" ]; then echo "SHA256   $file: does not match the manifest" >&2; bad=1; continue; fi
  echo "ok       $file"
done < "$MAN"
[ "$bad" = 0 ] || { echo "nothing installed: fix the files above and run again" >&2; exit 1; }

while read -r want size file dest opt; do   # pass 2: install
  case $want in ''|'#'*) continue;; esac
  out="$ROOT/$dest"
  src=$(locate "$file"); [ -n "$src" ] || continue            # an optional file the folder does not have
  mkdir -p "$(dirname "$out")"
  if [ -f "$out" ] && [ ! -L "$out" ] && [ "$(sha "$out")" = "$want" ]; then echo "present  $dest"; continue; fi
  rm -f "$out"; cp "$src" "$out"; echo "installed $dest"
done < "$MAN"
[ "$novid" = 0 ] || echo "NOTE: the probe/timing videos (*.mkv) are release assets, not in git: for the startup self-check clip and tools/time_detector.py run tools/fetch_models.sh --url https://github.com/AIofSauron/sulimo/releases/download/assets-v1"
echo "done: models are in $ROOT/models. Next: build, then the main net's engine (docs/runbooks/get-the-models.md)."
