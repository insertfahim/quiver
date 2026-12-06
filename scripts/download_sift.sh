#!/usr/bin/env bash
# Download the SIFT-small corpus (10k base / 100 query vectors, 128-d, ~5 MB) from
# the INRIA TEXMEX site into datasets/siftsmall/. Datasets are gitignored.
set -euo pipefail

DEST="${1:-datasets}"
URL="ftp://ftp.irisa.fr/local/texmex/corpus/siftsmall.tar.gz"

mkdir -p "$DEST"
if [[ -f "$DEST/siftsmall/siftsmall_base.fvecs" ]]; then
  echo "SIFT-small already present in $DEST/siftsmall"
  exit 0
fi
curl --fail --silent --show-error --max-time 300 -o "$DEST/siftsmall.tar.gz" "$URL"
tar -xzf "$DEST/siftsmall.tar.gz" -C "$DEST"
rm "$DEST/siftsmall.tar.gz"
echo "SIFT-small extracted to $DEST/siftsmall"
