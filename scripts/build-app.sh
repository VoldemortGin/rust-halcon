#!/bin/bash
# 完整构建流程：Rust 后端 → Swift 前端
#
# 用法：
#   ./scripts/build-app.sh [release|debug]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
PROFILE="${1:-debug}"

cd "$PROJECT_DIR"

# === 第一步：构建 Rust 后端 ===
echo "=== [1/2] 构建 Rust 后端 ==="
"$SCRIPT_DIR/build-rust.sh" "$PROFILE"

if [ "$PROFILE" = "release" ]; then
    LIB_DIR="$PROJECT_DIR/target/release"
else
    LIB_DIR="$PROJECT_DIR/target/debug"
fi

HEADER_DIR="$PROJECT_DIR/crates/halcon-ffi/include"

# === 第二步：构建 Swift 前端 ===
echo ""
echo "=== [2/2] 构建 Swift 前端 ==="
cd "$PROJECT_DIR/VisionInspect"

# 设置链接路径供 Swift Package 使用
export LIBRARY_SEARCH_PATHS="$LIB_DIR"
export HEADER_SEARCH_PATHS="$HEADER_DIR"

if [ "$PROFILE" = "release" ]; then
    swift build -c release \
        -Xlinker -L"$LIB_DIR" \
        -Xlinker -lhalcon_ffi \
        -Xcc -I"$HEADER_DIR"
else
    swift build \
        -Xlinker -L"$LIB_DIR" \
        -Xlinker -lhalcon_ffi \
        -Xcc -I"$HEADER_DIR"
fi

echo ""
echo "=== 构建完成 ==="
echo "运行应用: swift run -Xlinker -L\"$LIB_DIR\" -Xlinker -lhalcon_ffi"
echo "或设置 DYLD_LIBRARY_PATH=$LIB_DIR 后运行 .build/debug/VisionInspect"
