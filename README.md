# Rust Halcon

Rust 实现的机器视觉后端 + SwiftUI macOS 前端应用。

## 项目结构

```
rust-halcon/
├── crates/
│   ├── halcon-core      # 核心数据类型（HImage, HRegion, HContour）
│   ├── halcon-imgproc   # 图像处理算法（基于 OpenCV）
│   ├── halcon-io        # 图像读写
│   └── halcon-ffi       # C FFI 接口层，供 Swift 调用
├── VisionInspect/       # SwiftUI macOS 前端应用
└── scripts/
    ├── build-rust.sh    # 构建 Rust 后端
    └── build-app.sh     # 一键构建 Rust + Swift
```

## 系统要求

- **macOS** 14.0+
- **Rust** 1.75+（推荐通过 [rustup](https://rustup.rs/) 安装）
- **Swift** 5.10+（随 Xcode 附带）
- **OpenCV 4**（Rust opencv crate 的运行时依赖）
- **LLVM/Clang**（opencv crate 编译时需要，Xcode 自带或通过 Homebrew 安装）

## 依赖安装

```bash
# 安装 Rust（如果没有）
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# 安装 OpenCV（必须）
brew install opencv

# 安装 LLVM（如果编译 opencv crate 时报 clang 错误）
brew install llvm
```

## 构建与运行

### 一键构建

```bash
./scripts/build-app.sh
```

### 运行应用

```bash
# 方式一：通过 swift run
swift run --package-path VisionInspect \
  -Xlinker -L"$(pwd)/target/debug" \
  -Xlinker -lhalcon_ffi

# 方式二：直接运行二进制
DYLD_LIBRARY_PATH=$(pwd)/target/debug \
  VisionInspect/.build/debug/VisionInspect
```

### 仅构建/测试 Rust 后端

```bash
cargo build
cargo test
```

### Release 构建

```bash
./scripts/build-app.sh release
```

## 功能概览

### 图像处理

- 高斯/中值/均值/双边滤波
- Canny/Sobel/Laplacian 边缘检测
- 全局/Otsu/自适应阈值二值化
- 膨胀/腐蚀/开运算/闭运算/顶帽/黑帽 形态学操作
- 轮廓查找与分析（面积、周长、圆度、外接矩形、质心）
- 区域生成与分析
- 直方图均衡化、颜色空间转换、裁剪

## 常见问题

### 编译 opencv crate 失败

确保已安装 OpenCV 和 LLVM：

```bash
brew install opencv llvm
```

如果仍然报错，尝试设置环境变量：

```bash
export OPENCV_LINK_LIBS=opencv4
export OPENCV_INCLUDE_PATHS=$(brew --prefix opencv)/include/opencv4
export OPENCV_LINK_PATHS=$(brew --prefix opencv)/lib
```

### 运行时找不到 libhalcon_ffi.dylib

需要设置动态库搜索路径：

```bash
export DYLD_LIBRARY_PATH=$(pwd)/target/debug
```

## License

MIT OR Apache-2.0
