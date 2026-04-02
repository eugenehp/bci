#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-assets/nifti-viewer.png}"
NIFTI="${2:-data/example4d.nii.gz}"

mkdir -p "$(dirname "$OUT")"

echo "Starting viewer..."
cargo run -p nifti-viewer -- "$NIFTI" >/tmp/nifti-viewer.log 2>&1 &
APP_PID=$!
trap 'kill $APP_PID >/dev/null 2>&1 || true' EXIT

sleep 3

echo "Capturing viewer window only..."

WINDOW_ID="$({
  VIEWER_PID="$APP_PID" swift - <<'SWIFT'
import Foundation
import CoreGraphics

let pid = Int(String(cString: getenv("VIEWER_PID")!))!
let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
for info in windows {
    guard let ownerPID = info[kCGWindowOwnerPID as String] as? Int, ownerPID == pid else { continue }
    guard let windowID = info[kCGWindowNumber as String] as? Int else { continue }
    print(windowID)
    break
}
SWIFT
} | head -n1)"

if [[ -z "${WINDOW_ID}" ]]; then
  echo "Could not find viewer window; falling back to full-screen capture."
  screencapture -x "$OUT"
else
  # macOS single-window capture (no sound/flash, no shadow)
  screencapture -x -o -l "$WINDOW_ID" "$OUT"
fi

echo "Saved screenshot: $OUT"
