#!/usr/bin/env bash
set -euo pipefail

# Builds dist/Glimmer15-Blood.app and dist/Glimmer15-Blood.dmg (Apple Silicon macOS 14+).
# Zero Xcode project required — uses swiftc + AppKit/SwiftUI + hdiutil directly.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
APP_DIR="$DIST_DIR/Glimmer15-Blood.app"
DMG_STAGE="$DIST_DIR/dmg-stage"
DMG_OUT="$DIST_DIR/Glimmer15-Blood.dmg"

if [[ ! -x "$ROOT_DIR/bin/blood_cpp" ]]; then
  echo "Error: $ROOT_DIR/bin/blood_cpp missing. Build it first with: blood build bcpp.main --release -o bin/blood_cpp" >&2
  exit 1
fi

rm -rf "$APP_DIR" "$DMG_STAGE" "$DMG_OUT"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources/bin" "$APP_DIR/Contents/Resources/scripts"

echo "==> Compiling SwiftUI menu bar app (arm64-apple-macos14.0) ..."
swiftc \
  -O \
  -parse-as-library \
  -target arm64-apple-macos14.0 \
  -framework SwiftUI \
  -framework AppKit \
  -framework Metal \
  -framework CryptoKit \
  "$ROOT_DIR/macos/GlimmerMenuBar/GlimmerMenuBarApp.swift" \
  -o "$APP_DIR/Contents/MacOS/Glimmer15-Blood"

cp "$ROOT_DIR/macos/GlimmerMenuBar/Info.plist" "$APP_DIR/Contents/Info.plist"
cp "$ROOT_DIR/bin/blood_cpp" "$APP_DIR/Contents/Resources/bin/blood_cpp"
cp "$ROOT_DIR/SHA256SUMS" "$APP_DIR/Contents/Resources/SHA256SUMS"
cp "$ROOT_DIR/scripts/"* "$APP_DIR/Contents/Resources/scripts/"
chmod +x "$APP_DIR/Contents/MacOS/Glimmer15-Blood" \
         "$APP_DIR/Contents/Resources/bin/blood_cpp" \
         "$APP_DIR/Contents/Resources/scripts/"*.sh \
         "$APP_DIR/Contents/Resources/scripts/glimmer15-blood"

# Generate clean macOS AppIcon.icns via CoreGraphics/AppKit (zero external asset tools)
ICONSET_DIR="$DIST_DIR/AppIcon.iconset"
rm -rf "$ICONSET_DIR"
mkdir -p "$ICONSET_DIR"
swift - "$ICONSET_DIR" <<'SWIFT'
import AppKit
import Foundation

let outDir = URL(fileURLWithPath: CommandLine.arguments[1])
let sizes: [(String, Int)] = [
    ("icon_16x16.png", 16), ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32), ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128), ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256), ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512), ("icon_512x512@2x.png", 1024),
]

for (name, px) in sizes {
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
    )!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let rect = NSRect(x: 0, y: 0, width: px, height: px)
    let r = CGFloat(px) * 0.22
    let bg = NSBezierPath(roundedRect: rect.insetBy(dx: CGFloat(px)*0.04, dy: CGFloat(px)*0.04), xRadius: r, yRadius: r)
    let grad = NSGradient(
        starting: NSColor(calibratedRed: 0.10, green: 0.09, blue: 0.18, alpha: 1.0),
        ending: NSColor(calibratedRed: 0.48, green: 0.08, blue: 0.22, alpha: 1.0)
    )!
    grad.draw(in: bg, angle: -45)

    // Stylized lightning bolt glyph
    let bolt = NSBezierPath()
    let s = CGFloat(px)
    bolt.move(to: NSPoint(x: s * 0.56, y: s * 0.84))
    bolt.line(to: NSPoint(x: s * 0.28, y: s * 0.48))
    bolt.line(to: NSPoint(x: s * 0.49, y: s * 0.48))
    bolt.line(to: NSPoint(x: s * 0.42, y: s * 0.16))
    bolt.line(to: NSPoint(x: s * 0.72, y: s * 0.54))
    bolt.line(to: NSPoint(x: s * 0.51, y: s * 0.54))
    bolt.close()
    NSColor(calibratedRed: 1.0, green: 0.84, blue: 0.32, alpha: 1.0).setFill()
    bolt.fill()
    NSGraphicsContext.restoreGraphicsState()

    let png = rep.representation(using: .png, properties: [:])!
    try! png.write(to: outDir.appendingPathComponent(name))
}
SWIFT
iconutil -c icns "$ICONSET_DIR" -o "$APP_DIR/Contents/Resources/AppIcon.icns"
rm -rf "$ICONSET_DIR"

echo "==> Ad-hoc signing Glimmer15-Blood.app ..."
codesign --force --deep --sign - "$APP_DIR"

echo "==> Packaging $DMG_OUT ..."
mkdir -p "$DMG_STAGE"
cp -R "$APP_DIR" "$DMG_STAGE/"
ln -s /Applications "$DMG_STAGE/Applications"
hdiutil create -volname "Glimmer15-Blood" -srcfolder "$DMG_STAGE" -fs HFS+ -ov -format UDZO "$DMG_OUT" >/dev/null
rm -rf "$DMG_STAGE"

echo "==> Built:"
ls -lh "$DMG_OUT"
