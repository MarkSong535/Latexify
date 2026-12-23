#!/bin/sh
# Build Latexify.app and the lxcli test tool into build/.
# Signs with the first codesigning identity (as Muly's experiments/screen_watch/run.sh does) so the
# Screen Recording grant stays attached to a stable identity across rebuilds; ad hoc otherwise.
set -e
cd "$(dirname "$0")"
mkdir -p build
VERSION=$(cat VERSION)  # one source of truth: the app, and the Release workflow's tag v$VERSION
CFLAGS="-fobjc-arc -O2 -Wall -Wno-implicit-enum-enum-cast -Wno-unused-variable -mmacosx-version-min=15.2 -I Sources"
FW="-framework Foundation -framework AppKit -framework CoreML -framework Vision -framework ScreenCaptureKit -framework Carbon -framework ServiceManagement -framework CoreGraphics -framework ImageIO -framework CoreImage"
CORE="Sources/LXRecognizer.m Sources/ink_moe.m Sources/ternary.c"
clang $CFLAGS $FW Sources/lxcli.m $CORE -o build/lxcli
clang $CFLAGS $FW Sources/main.m $CORE -o build/Latexify

APP=build/Latexify.app
rm -rf $APP
mkdir -p $APP/Contents/MacOS $APP/Contents/Resources
cp build/Latexify $APP/Contents/MacOS/Latexify
cp assets/Latexify.icns "$APP/Contents/Resources/"
cp LICENSE "$APP/Contents/Resources/LICENSE"
cp -R Models/moe $APP/Contents/Resources/moe
cp -R Models/moe-ternary $APP/Contents/Resources/moe-ternary
rm -f $APP/Contents/Resources/moe-ternary/report.json
cat > $APP/Contents/Info.plist <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.marksongtech.latex</string>
<key>CFBundleIconFile</key><string>Latexify.icns</string>
<key>CFBundleName</key><string>Latexify</string>
<key>CFBundleDisplayName</key><string>Latexify</string>
<key>CFBundleExecutable</key><string>Latexify</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>$VERSION</string>
<key>CFBundleVersion</key><string>$VERSION</string>
<key>LSMinimumSystemVersion</key><string>15.2</string>
<key>LSUIElement</key><true/>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
ID=$(security find-identity -p codesigning -v | awk "/\"/{print \$2; exit}")
codesign -s "${ID:--}" --force --deep $APP >/dev/null 2>&1 || codesign -s - --force --deep $APP
codesign -dv $APP 2>&1 | grep -E "^(Identifier|Authority)=" | head -2
echo "built $(pwd)/$APP"

# ./build.sh install: replace /Applications/Latexify.app and start it. The first launch from
# /Applications turns on Open at Login (toggle it in the menu).
if [ "$1" = install ]; then
  pkill -x Latexify 2>/dev/null || true
  sleep 1
  rm -rf /Applications/Latexify.app
  ditto $APP /Applications/Latexify.app
  open /Applications/Latexify.app
  echo "installed /Applications/Latexify.app"
fi

# ./build.sh bench: the benchmark tool (tests/lxbench.m); see BENCHMARK.md.
if [ "$1" = bench ]; then
  clang $CFLAGS $FW -framework IOKit -lIOReport -I tests tests/lxbench.m $CORE -o build/lxbench
  clang $CFLAGS $FW -framework IOKit -lIOReport -I tests tests/lxvariants.m $CORE -o build/lxvariants
  echo "built $(pwd)/build/lxbench and build/lxvariants"
fi

# ./build.sh dmg: package the signed app for drag-and-drop installation.
if [ "$1" = dmg ]; then
  stage=$(mktemp -d build/dmg.XXXXXX)
  trap 'rm -rf "$stage"' EXIT
  ditto "$APP" "$stage/Latexify.app"
  ln -s /Applications "$stage/Applications"
  codesign --verify --deep --strict "$stage/Latexify.app"
  dmg="Latexify-$VERSION.dmg"
  hdiutil create -ov -volname Latexify -srcfolder "$stage" -fs HFS+ -format UDZO "build/$dmg"
  hdiutil verify "build/$dmg"
  (cd build && shasum -a 256 "$dmg" > "$dmg.sha256")
fi
