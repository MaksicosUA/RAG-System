#!/usr/bin/env bash
# Download the pinned static Qdrant binary into <main checkout>/tools/qdrant and verify it.
# Usage: scripts/get-qdrant.sh   (idempotent: does nothing if the right version is installed)
set -euo pipefail

VERSION="1.20.2"
ASSET="qdrant-x86_64-unknown-linux-musl.tar.gz"
SHA256="7c3e956b97830a9faa6391540330380c2fa4aa2f92df99bd8d1880a703b922af"
URL="https://github.com/qdrant/qdrant/releases/download/v${VERSION}/${ASSET}"

# tools/ lives in the main checkout so all worktrees share one binary.
ROOT="$(cd "$(git rev-parse --path-format=absolute --git-common-dir)/.." && pwd)"
TOOLS="$ROOT/tools"
BIN="$TOOLS/qdrant"

if [[ -x "$BIN" ]] && "$BIN" --version 2>/dev/null | grep -q "$VERSION"; then
    echo "qdrant $VERSION already installed: $BIN"
    exit 0
fi

mkdir -p "$TOOLS"
tmp="$(mktemp -d "$TOOLS/.download.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

echo "downloading $URL"
curl -fsSL --retry 3 -o "$tmp/$ASSET" "$URL"
echo "$SHA256  $tmp/$ASSET" | sha256sum --check --status \
    || { echo "sha256 mismatch for $ASSET" >&2; exit 1; }

tar -xzf "$tmp/$ASSET" -C "$tmp" qdrant
install -m 0755 "$tmp/qdrant" "$BIN"
"$BIN" --version
