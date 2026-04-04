#!/bin/bash
# 创建 macOS .app 包并运行应用
#
# 裸二进制文件在 macOS 上无法正确获得 GUI 激活（窗口/Dock），
# 必须打包为 .app bundle 才能正常显示界面。
#
# 用法：
#   ./scripts/run-app.sh [release|debug]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
PROFILE="${1:-debug}"

cd "$PROJECT_DIR"

# === 第一步：构建应用 ===
echo "=== [1/3] 构建应用 ==="
"$SCRIPT_DIR/build-app.sh" "$PROFILE"

# === 确定路径 ===
if [ "$PROFILE" = "release" ]; then
    SWIFT_BUILD_DIR="$PROJECT_DIR/VisionInspect/.build/arm64-apple-macosx/release"
    RUST_LIB_DIR="$PROJECT_DIR/target/release"
else
    SWIFT_BUILD_DIR="$PROJECT_DIR/VisionInspect/.build/arm64-apple-macosx/debug"
    RUST_LIB_DIR="$PROJECT_DIR/target/debug"
fi

BINARY_SRC="$SWIFT_BUILD_DIR/VisionInspect"
DYLIB_SRC="$RUST_LIB_DIR/libhalcon_ffi.dylib"

if [ ! -f "$BINARY_SRC" ]; then
    echo "错误: 找不到二进制文件 $BINARY_SRC"
    exit 1
fi

if [ ! -f "$DYLIB_SRC" ]; then
    echo "错误: 找不到动态库 $DYLIB_SRC"
    exit 1
fi

# === 第二步：创建 .app bundle ===
echo ""
echo "=== [2/3] 创建 .app bundle ==="

APP_DIR="$PROJECT_DIR/target/VisionInspect.app"
CONTENTS_DIR="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
FRAMEWORKS_DIR="$CONTENTS_DIR/Frameworks"

# 清理旧 bundle
rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$FRAMEWORKS_DIR"

# 复制二进制文件
cp "$BINARY_SRC" "$MACOS_DIR/VisionInspect"

# 复制动态库
cp "$DYLIB_SRC" "$FRAMEWORKS_DIR/libhalcon_ffi.dylib"

# 生成 Info.plist
cat > "$CONTENTS_DIR/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>
    <string>VisionInspect</string>
    <key>CFBundleIdentifier</key>
    <string>com.halcon.VisionInspect</string>
    <key>CFBundleName</key>
    <string>VisionInspect</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleVersion</key>
    <string>1.0</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>LSUIElement</key>
    <false/>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
</dict>
</plist>
PLIST

echo "  Info.plist 已生成"

# === 修复 dylib rpath ===
# 获取当前 dylib 引用路径
OLD_DYLIB_PATH=$(otool -L "$MACOS_DIR/VisionInspect" | grep 'libhalcon_ffi.dylib' | awk '{print $1}')

if [ -n "$OLD_DYLIB_PATH" ]; then
    install_name_tool -change \
        "$OLD_DYLIB_PATH" \
        "@executable_path/../Frameworks/libhalcon_ffi.dylib" \
        "$MACOS_DIR/VisionInspect"
    echo "  dylib rpath 已修复: $OLD_DYLIB_PATH → @executable_path/../Frameworks/libhalcon_ffi.dylib"
else
    echo "警告: 未找到 libhalcon_ffi.dylib 引用，跳过 rpath 修复"
fi

# 同时修复 dylib 自身的 install name
install_name_tool -id \
    "@executable_path/../Frameworks/libhalcon_ffi.dylib" \
    "$FRAMEWORKS_DIR/libhalcon_ffi.dylib"

echo "  .app bundle 创建完成: $APP_DIR"

# === 第三步：运行应用 ===
echo ""
echo "=== [3/3] 启动应用 ==="
open "$APP_DIR"
