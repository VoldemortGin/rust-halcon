#!/bin/bash
# 构建 Rust 后端库，供 SwiftUI 前端使用
#
# 用法：
#   ./scripts/build-rust.sh [release|debug]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
PROFILE="${1:-debug}"

cd "$PROJECT_DIR"

echo "=== 构建 Rust 后端 ($PROFILE) ==="

if [ "$PROFILE" = "release" ]; then
    cargo build --release
    LIB_DIR="target/release"
else
    cargo build
    LIB_DIR="target/debug"
fi

# 确认 cbindgen 生成了头文件
HEADER="crates/halcon-ffi/include/halcon_ffi.h"
if [ ! -f "$HEADER" ]; then
    echo "警告: 头文件未生成 — cbindgen 可能未运行"
    exit 1
fi

echo ""
echo "=== Rust 构建完成 ==="
echo "静态库: $LIB_DIR/libhalcon_ffi.a"
echo "动态库: $LIB_DIR/libhalcon_ffi.dylib"
echo "头文件: $HEADER"
