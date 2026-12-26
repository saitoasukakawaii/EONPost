#!/bin/bash
# Noninteractive integration check. Output directory must be new.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
app="${1:?pass a built EONPost.app directory}"
destination="${2:?pass a new test output directory}"
mkdir -p "$destination"
destination="$(cd "$destination" && pwd)"
codesign --verify --deep --strict "$app"
swiftc -swift-version 6 -parse-as-library -target "$(uname -m)-apple-macos14.0" \
  -module-cache-path "$destination/swift-cache" "$repo"/macOS/{Engine,Workbench,Report}.swift \
  "$repo/tests/MacCheck.swift" -o "$destination/check-mac"
resources="$(cd "$app/Contents/Resources" && pwd)"
"$destination/check-mac" "$resources" "$destination/run" "${3:-$resources/Demo/input/bend/bend.pvd}"
