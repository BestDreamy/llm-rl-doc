#!/usr/bin/env bash
set -euo pipefail

TAG="${1:?用法: scripts/release.sh vX.Y.Z（tag 需已推送到 origin）}"
cd "$(git rev-parse --show-toplevel)"

BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT
git archive "$TAG" | tar x -C "$BUILD"
[ -d tikz-cache ] && cp -r tikz-cache "$BUILD/"

make -C "$BUILD" JOBS="$(nproc)"
PDF="$BUILD/llm-rl-notes.pdf"
cp "$BUILD/讲义.pdf" "$PDF"

if gh release view "$TAG" >/dev/null 2>&1; then
  gh release upload "$TAG" "$PDF" --clobber
else
  gh release create "$TAG" "$PDF" --verify-tag --title "$TAG" --generate-notes
fi
