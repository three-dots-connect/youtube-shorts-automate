#!/usr/bin/env bash
# Download a static FFmpeg + FFprobe build into ./bin (no sudo required).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="$ROOT/bin"
URL="${FFMPEG_STATIC_URL:-https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz}"

mkdir -p "$BIN_DIR"

if [[ -x "$BIN_DIR/ffmpeg" && -x "$BIN_DIR/ffprobe" ]]; then
  echo "✓ ffmpeg/ffprobe already present in $BIN_DIR"
  "$BIN_DIR/ffmpeg" -version | head -1
  exit 0
fi

echo "→ Downloading $URL"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
curl -fsSL -o "$tmp/ffmpeg.tar.xz" "$URL"
tar -xf "$tmp/ffmpeg.tar.xz" -C "$tmp"
src="$(find "$tmp" -maxdepth 1 -type d -name 'ffmpeg-*-static' | head -1)"
install -m 0755 "$src/ffmpeg" "$BIN_DIR/ffmpeg"
install -m 0755 "$src/ffprobe" "$BIN_DIR/ffprobe"
echo "✓ Installed:"
"$BIN_DIR/ffmpeg" -version | head -1
"$BIN_DIR/ffprobe" -version | head -1
