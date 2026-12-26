#!/bin/bash
# Build into a fresh subdirectory. Existing app bundles are never replaced.
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
output="${1:-$repo/build/macOS}"
mode="${2:-}"
if [[ -n "$mode" && "$mode" != "--standalone" ]] || [[ $# -gt 2 ]]; then
  echo "Usage: bash macOS/build.sh [output-directory] [--standalone]" >&2
  exit 2
fi
mkdir -p "$output"
output="$(cd "$output" && pwd)"
if [[ -e "$output/EONPost.app" || -L "$output/EONPost.app" ]]; then
  echo "Choose another directory. EONPost.app already exists in $output" >&2
  exit 2
fi
python="${EONPOST_PYTHON:-$repo/.venv/bin/python}"
if ! [[ -x "$python" ]]; then
  echo "Set EONPOST_PYTHON to a Python with EONPost dependencies or use .venv/bin/python" >&2
  exit 2
fi
work="$(mktemp -d "$output/.eonpost-build-XXXXXXXX")"
app="$work/EONPost.app"
resources="$app/Contents/Resources"
mkdir -p "$resources" "$app/Contents/MacOS" "$output/swift-cache"
swift=(swiftc -swift-version 6 -target "$(uname -m)-apple-macos14.0" -module-cache-path "$output/swift-cache")
cp "$repo/macOS/Info.plist" "$app/Contents/Info.plist"
plutil -lint "$app/Contents/Info.plist"
"${swift[@]}" "$repo/macOS/Icon.swift" -o "$work/icon"
"$work/icon" "$work/AppIcon.iconset"
iconutil --convert icns "$work/AppIcon.iconset" --output "$resources/AppIcon.icns"
"${swift[@]}" -parse-as-library -O "$repo"/macOS/{Engine,Workbench,Report,Main}.swift -o "$app/Contents/MacOS/EONPost"
if [[ "$mode" == "--standalone" ]]; then
  "$python" "$repo/macOS/prepare.py" "$resources" --standalone
else
  "$python" "$repo/macOS/prepare.py" "$resources"
fi
codesign --force --sign - --timestamp=none "$app"
codesign --verify --deep --strict --verbose=1 "$app"
mv "$app" "$output/EONPost.app"
echo "Built $output/EONPost.app"
