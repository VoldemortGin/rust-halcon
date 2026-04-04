# Rust-Halcon 功能手册

> Rust 实现的工业级机器视觉库，对标 MVTec HALCON，配合 SwiftUI macOS 前端。

## 项目概览

| 指标 | 数值 |
|------|------|
| 公开 API 函数/方法 | ~195 |
| FFI 导出 C 函数 | 91 |
| 单元测试 | 332 |
| Crate 数量 | 7 |
| 支持平台 | macOS (可扩展至 Linux/Windows) |

### Crate 架构

```
halcon-core          纯 Rust 核心数据结构（无 OpenCV 依赖）
halcon-imgproc       图像处理算法（纯 Rust + OpenCV）
halcon-io            图像文件 I/O（纯 Rust，image crate）
halcon-pipeline      Pipeline 执行引擎
halcon-acquisition   相机采集模拟
halcon-deep-learning 深度学习推理（ONNX Runtime + Apple MLX）
halcon-ffi           C ABI 导出层（cbindgen 自动生成头文件）
VisionInspect        SwiftUI macOS 前端应用
```

---

## 1. 核心数据结构 (`halcon-core`)

### 1.1 图像 — `HImage`

通用图像容器，支持 7 种像素格式。

| 格式 | 每像素字节 | 通道数 | 位深 |
|------|-----------|--------|------|
| Mono8 | 1 | 1 | 8 |
| Mono16 | 2 | 1 | 16 |
| Float32 | 4 | 1 | 32 |
| Rgb24 | 3 | 3 | 8 |
| Bgr24 | 3 | 3 | 8 |
| Rgba32 | 4 | 4 | 8 |
| Bgra32 | 4 | 4 | 8 |

**主要操作：**
- `HImage::new()` / `zeros()` — 创建图像
- `row()` / `row_mut()` — 按行访问像素
- `roi()` — 零拷贝子区域视图（`HImageView`）
- `crop()` — 拷贝裁剪
- `into_raw()` — 零拷贝提取底层数据

### 1.2 区域 — `HRegion`（游程编码 RLE）

二值区域，使用游程编码（Run-Length Encoding）高效存储。

**构造：**
- `empty()` / `rectangle()` / `circle()` / `from_binary_image()` / `from_runs()`

**集合运算：**
- `union()` / `intersection()` / `difference()` / `complement()` / `contains()`

**形状特征（11 种）：**
- `area()` / `bounding_box()` / `centroid()`
- `perimeter()` / `compactness()` / `circularity()`
- `rectangularity()` / `aspect_ratio()` / `orientation()`
- `moments()` — 二阶中心矩 (μ20, μ02, μ11)
- `convexity()` — 面积 / 凸包面积

**连通域分析：**
- `connection(region)` — Union-Find 连通域标记
- `select_shape(regions, feature, min, max)` — 按特征筛选

**几何分析：**
- `convex_hull_contour()` / `convex_hull_region()` — 凸包
- `min_enclosing_circle()` — 最小外接圆
- `min_area_rect()` — 最小面积外接旋转矩形
- `ellipse_fit()` — 椭圆拟合

### 1.3 亚像素轮廓 — `HContour` / `HContours`（XLD）

亚像素精度的点序列轮廓。

- `perimeter()` / `area()` / `circularity()` / `centroid()` / `bounding_box()`
- `select_by_area()` / `select_by_circularity()` — 筛选

### 1.4 几何图元

| 类型 | 方法 |
|------|------|
| `Point2D` | `distance_to()`, `distance_sq()` |
| `Line2D` | `from_two_points()`, `distance_to_point()`, `angle_to()` |
| `LineSegment2D` | `length()`, `angle()`, `midpoint()` |
| `Circle2D` | `area()`, `circumference()`, `contains()` |
| `Ellipse2D` | `area()`, `perimeter()`（Ramanujan 近似）, `contains()`, `to_contour()` |
| `RotatedRect2D` | `corners()`, `area()` |

**拟合算法：**
- `fit_line_least_squares()` — 最小二乘直线拟合
- `fit_circle_least_squares()` — Kasa 圆拟合
- `fit_ellipse_least_squares()` — Fitzgibbon 椭圆拟合
- `convex_hull()` — Andrew 单调链凸包 O(n log n)
- `min_enclosing_circle()` — Welzl 最小外接圆
- `min_area_rect()` — 旋转卡尺最小面积矩形

### 1.5 仿射变换 — `HomMat2D`

基于 nalgebra 的 3x3 齐次变换矩阵。

- `identity()` / `translate()` / `rotate()` / `scale()`
- `compose()` / `inverse()`
- `transform_point()` / `transform_points()`

### 1.6 3D 数据结构

| 类型 | 说明 |
|------|------|
| `Point3D` | 三维点，`distance_to()` |
| `HeightMap` | 2.5D 高度图，带 XYZ 缩放因子 |
| `PointCloud` | 点云，PLY 读写，凸包/质心 |
| `BoundingBox3D` | 三维包围盒 |

### 1.7 性能分析 — `Profiler`

- `time()` — 计时闭包
- `stats()` — 获取统计（min/max/mean/total/count）
- `report()` — 格式化报告
- `SystemInfo::current()` — CPU 核数/OS/架构

---

## 2. 图像处理 (`halcon-imgproc`)

### 2.1 滤波

| 函数 | 说明 | 实现 |
|------|------|------|
| `gaussian_blur()` | 高斯模糊 | OpenCV |
| `median_blur()` | 中值滤波 | OpenCV |
| `mean_blur()` | 均值滤波 | OpenCV |
| `bilateral_filter()` | 双边滤波 | OpenCV |

### 2.2 阈值分割

| 函数 | 说明 | 实现 |
|------|------|------|
| `threshold()` | 全局阈值 | 纯 Rust |
| `threshold_to_region()` | 阈值直接生成 RLE Region | 纯 Rust |
| `otsu_threshold()` | Otsu 自动阈值 | OpenCV |
| `adaptive_threshold()` | 自适应阈值（高斯/均值） | OpenCV |

### 2.3 边缘检测

| 函数 | 说明 | 实现 |
|------|------|------|
| `canny()` | Canny 边缘 | OpenCV |
| `sobel()` | Sobel 梯度 | OpenCV |
| `laplacian()` | Laplacian 算子 | OpenCV |

### 2.4 亚像素边缘提取

| 函数 | 说明 | 实现 |
|------|------|------|
| `edges_sub_pix()` | 亚像素边缘提取（Gaussian 梯度 + NMS + 滞后 + 抛物线插值） | 纯 Rust |
| `edges_sub_pix_canny()` | Canny + 亚像素精化 | OpenCV + Rust |
| `threshold_sub_pix()` | Marching Squares 等值线提取 | 纯 Rust |

### 2.5 形态学

| 函数 | 说明 |
|------|------|
| `dilate()` / `erode()` | 膨胀 / 腐蚀（可配置核形状、迭代次数） |
| `opening()` / `closing()` | 开运算 / 闭运算 |
| `top_hat()` / `black_hat()` | 顶帽 / 黑帽变换 |

核形状：`Rect` / `Cross` / `Ellipse`

### 2.6 图像算术（11 种运算）

**二元运算：** `add_image` / `sub_image` / `mult_image` / `abs_diff_image` / `max_image` / `min_image`
**一元运算：** `scale_image` / `invert_image`
**位运算：** `and_image` / `or_image` / `xor_image`

所有运算支持 Mono8/Mono16/Float32/Rgb24/Rgba32，使用饱和运算防止溢出。

### 2.7 色彩空间转换（17 个函数）

| 转换 | 正向 | 反向 |
|------|------|------|
| RGB ↔ Gray | `rgb_to_gray()` | `gray_to_rgb()` |
| RGB ↔ BGR | `rgb_to_bgr()` | `bgr_to_rgb()` |
| RGB ↔ HSV | `rgb_to_hsv()` | `hsv_to_rgb()` |
| RGB ↔ HSL | `rgb_to_hsl()` | `hsl_to_rgb()` |
| RGB ↔ Lab | `rgb_to_lab()` | `lab_to_rgb()` |
| RGB ↔ YUV | `rgb_to_yuv()` | `yuv_to_rgb()` |
| RGB ↔ YCrCb | `rgb_to_ycrcb()` | `ycrcb_to_rgb()` |

**通道操作：** `decompose3()` / `compose3()` / `count_channels()`

全部纯 Rust 实现，自动处理 RGB/BGR 输入。

### 2.8 直方图分析

| 函数 | 说明 |
|------|------|
| `gray_histo()` | 区域内灰度直方图（256 bins） |
| `gray_histo_full()` | 全图灰度直方图 |
| `min_max_gray()` | 区域内最小/最大灰度 |
| `mean_gray()` | 区域内平均灰度 |
| `intensity()` | 平均灰度 + 标准差（Welford 算法） |
| `gray_histo_range()` | 指定灰度范围内的像素计数 |

### 2.9 仿射/投影变换

| 函数 | 说明 |
|------|------|
| `affine_trans_image()` | 仿射变换图像 |
| `affine_trans_image_size()` | 指定输出尺寸的仿射变换 |
| `projective_trans_image()` | 投影变换（透视校正） |
| `affine_trans_region()` | 变换 Region |
| `affine_trans_contour()` / `contours()` | 变换轮廓 |

插值方式：`NearestNeighbor` / `Bilinear` / `Bicubic`

### 2.10 模板匹配

**NCC 匹配 (`NccModel`)：**
- `new()` — 从模板图像创建（支持旋转范围/步长）
- `find()` — 搜索匹配位置，返回 `Vec<MatchResult>`

**Shape-Based Matching (`ShapeModel`)：**
- `new()` — 从图像提取边缘方向特征
- `from_contour()` — 从轮廓创建
- `find()` — 基于边缘方向的粗搜 → 精搜匹配

辅助：`build_gradient_map()` / `non_max_suppression()`

### 2.11 1D 测量（Caliper）

| 函数 | 说明 |
|------|------|
| `MeasureHandle::new()` | 创建测量矩形（中心/半长/半宽/角度） |
| `extract_profile()` | 沿测量方向提取灰度剖面（双线性插值） |
| `measure_pos()` | 查找边缘过渡点（亚像素精度，抛物线插值） |
| `measure_pairs()` | 查找边缘对（测量宽度/间距） |

边缘类型：`Positive`（暗→亮）/ `Negative`（亮→暗）/ `All`

### 2.12 Hough 变换

| 函数 | 说明 |
|------|------|
| `hough_lines()` | 标准 Hough 直线检测 → `Vec<Line2D>` |
| `hough_line_segments()` | 概率 Hough → `Vec<LineSegment2D>` |
| `hough_circles()` | Hough 圆检测 → `Vec<Circle2D>` |
| `hough_line_accumulator()` | Hough 累加器可视化图像 |

### 2.13 FFT 频域滤波

| 函数 | 说明 |
|------|------|
| `fft_image()` / `ifft_image()` | 正/逆 FFT |
| `fft_magnitude()` / `fft_phase()` | 幅度谱/相位谱可视化 |
| `frequency_filter()` | 应用频域滤波器 |
| `fft_low_pass()` / `fft_high_pass()` / `fft_band_pass()` | 便捷滤波函数 |

**7 种滤波器：** 理想低通/高通/带通、高斯低通/高通、Butterworth 低通/高通

### 2.14 纹理检测

| 函数 | 说明 |
|------|------|
| `gabor_filter()` | Gabor 滤波（纹理方向/频率检测） |
| `laws_texture_energy()` | Laws 纹理能量（14 种核组合） |
| `glcm_features()` | GLCM 纹理特征（对比度/相关性/能量/均匀性/熵） |
| `lbp()` | 局部二值模式 |
| `VariationModel` | 金模板检测（train → inspect → 缺陷 Region） |

### 2.15 区域操作

- `reduce_domain()` — 将图像限制到指定区域（区域外像素置零）
- `equalize_hist()` — 直方图均衡化

### 2.16 轮廓查找

- `find_contours()` — OpenCV 轮廓查找（External/List/CComp/Tree 模式）

### 2.17 OCR（光学字符识别）

| 函数 | 说明 |
|------|------|
| `OcrModel::new()` | 创建 OCR 模型（指定字符归一化尺寸） |
| `OcrModel::train_char()` / `train_chars()` | 训练单个/批量字符 |
| `OcrModel::read_text()` | 分割 + 识别文本 |
| `segment_characters()` | 字符分割（连通域 + 排序） |
| `extract_char_features()` | 提取 4x4 网格强度特征 |

特征方法：4x4 网格归一化强度 + 余弦相似度最近邻匹配。模型可 JSON 序列化。

### 2.18 分类器

| 分类器 | 方法 |
|--------|------|
| `ClassifierKnn` | K 近邻（欧氏距离暴力搜索），`train()` / `classify()` |
| `ClassifierMlp` | 单隐藏层 MLP（sigmoid + 反向传播），`train()` / `train_epoch()` / `classify()` |

### 2.19 相机标定

| 函数 | 说明 |
|------|------|
| `find_checkerboard()` | 棋盘格角点检测（亚像素精化） |
| `find_circle_grid()` | 圆点阵检测 |
| `calibrate_camera()` | 单目相机标定 → 内参 + 畸变系数 + 外参 |
| `undistort_image()` | 去畸变 |
| `image_to_world()` / `world_to_image()` | 图像 ↔ 世界坐标变换 |

### 2.20 手眼标定

| 函数 | 说明 |
|------|------|
| `hand_eye_calibration()` | AX=XB 求解，4 种算法（Tsai/Park/Horaud/Daniilidis） |
| `compose_poses()` | 刚体变换复合 |
| `invert_pose()` | 刚体变换求逆 |
| `pose_to_hom_mat()` | 3D 位姿投影到 2D 齐次矩阵 |

设置模式：`EyeInHand`（相机装在机器人上）/ `EyeToHand`（相机固定看机器人）

### 2.21 条码/二维码识别

| 函数 | 说明 | 实现 |
|------|------|------|
| `find_qr_code()` | QR 码检测 + 解码 | OpenCV |
| `find_bar_code()` | 1D 条码（Code128/39/93/EAN/UPC/ITF/Codabar） | rxing |
| `find_data_matrix()` | Data Matrix 解码 | rxing |
| `detect_codes()` | 综合检测所有码类型 | 组合 |

### 2.22 3D 视觉

| 函数 | 说明 |
|------|------|
| `fit_plane()` | 最小二乘平面拟合（Cramer 法则） |
| `height_threshold()` | 高度图阈值 → Region |
| `subtract_plane()` | 减去拟合平面（平整度检测） |
| `stereo_disparity()` | 双目立体视差（StereoSGBM） |

---

## 3. 图像 I/O (`halcon-io`)

| 函数 | 说明 |
|------|------|
| `read_image()` | 读取 PNG/JPEG/BMP/TIFF/WebP |
| `write_image()` | 写入图像（格式由扩展名决定） |
| `rgb_to_gray()` / `gray_to_rgb()` | 颜色转换（BT.601） |

纯 Rust 实现，使用 `image` crate。

---

## 4. Pipeline 执行引擎 (`halcon-pipeline`)

### 支持的 20 种 Operation

| 类别 | 操作 |
|------|------|
| I/O | `ReadImage`, `WriteImage` |
| 预处理 | `GaussianBlur`, `MedianBlur`, `MeanBlur` |
| 分割 | `Threshold`, `OtsuThreshold`, `AdaptiveThreshold` |
| 形态学 | `Dilate`, `Erode`, `Opening`, `Closing` |
| 边缘 | `Canny`, `Sobel` |
| 区域 | `Connection`, `SelectShape` |
| 颜色 | `RgbToGray`, `EqualizeHist` |
| 算术 | `InvertImage`, `ScaleImage` |

**使用方式：**
```rust
let pipeline = Pipeline::from_json(json_str)?;
let results = pipeline.execute(PipelineValue::Image(image))?;
```

支持 JSON 序列化/反序列化，每步自动计时。

---

## 5. 相机采集 (`halcon-acquisition`)

### FrameGrabber trait

统一接口：`open()` → `grab_image()` → `close()`

### 实现

| 采集器 | 说明 |
|--------|------|
| `FileFrameGrabber` | 从文件夹按顺序读取图像，支持循环模式 |
| `TestPatternGrabber` | 生成合成测试图案 |

**5 种测试图案：** `GrayRamp` / `Checkerboard` / `Bars` / `Circle` / `Noise`

---

## 6. 深度学习 (`halcon-deep-learning`)

### 多后端架构

```
ExecutionProvider::CPU       → ONNX Runtime CPU
ExecutionProvider::CUDA      → ONNX Runtime + NVIDIA CUDA
ExecutionProvider::CoreML    → ONNX Runtime + Apple CoreML (Neural Engine)
ExecutionProvider::TensorRT  → ONNX Runtime + NVIDIA TensorRT
ExecutionProvider::MLX       → Apple MLX (原生 Apple Silicon)
```

编译时通过 feature flag 选择：
```bash
cargo build --features onnx-cuda     # NVIDIA
cargo build --features onnx-coreml   # Apple
cargo build --features mlx           # Apple MLX 原生
```

### 支持的 DL 任务

| 任务 | 函数 | 说明 |
|------|------|------|
| 图像分类 | `classify_image()` | Softmax + Top-K |
| 目标检测 | `detect_objects()` | YOLOv5/v8 格式，NMS，Letterbox |
| 语义分割 | `segment_image()` | 逐像素分类（argmax） |
| 实例分割 | `segment_instances()` | YOLO-Seg 原型 mask |
| 异常检测 | `detect_anomaly()` | 评分图 + 阈值判定 |
| 异常可视化 | `anomaly_heatmap()` | 彩色热力图 |
| 异常 → Region | `anomaly_to_region()` | 缺陷区域提取 |
| 文字检测 | `detect_text()` | DBNet / EAST 格式 |
| 文字识别 | `recognize_text()` | CRNN + CTC 解码 |
| 完整 OCR | `deep_ocr()` | 检测 + 识别两阶段 |
| 后端查询 | `available_backends()` | 列出可用后端和执行提供者 |

### 预处理

| Preset | 用途 |
|--------|------|
| `PreprocessParams::imagenet()` | 分类模型（ImageNet 归一化） |
| `PreprocessParams::yolo(w, h)` | 检测模型（0-1 缩放） |
| `PreprocessParams::normalize_01(w, h)` | 通用归一化 |

辅助：`preprocess_image()` / `resize_bilinear()` / `letterbox_resize()`

---

## 7. FFI 导出层 (`halcon-ffi`)

### 91 个 C 函数，按模块分布

| 模块 | 函数数 |
|------|--------|
| 图像生命周期/访问 | 12 |
| 算术 | 11 |
| 区域 | 15 |
| 轮廓 | 11 |
| 深度学习 | 9 |
| 变换 | 9 |
| 形态学 | 6 |
| 直方图 | 5 |
| 匹配 | 6 |
| Pipeline | 5 |
| 滤波 | 4 |
| 边缘 | 3 |
| 阈值 | 3 |
| 颜色 | 3 |
| 测量 | 3 |
| 错误 | 1 |

### FFI 设计模式

- **不透明指针**：所有 Rust 类型通过 `Box::into_raw` 导出为不透明 C 指针
- **Panic 安全**：`ffi_try!` / `ffi_try_val!` 宏包裹所有函数，`catch_unwind` 防止 panic 跨越 FFI
- **错误传播**：线程局部 `LAST_ERROR` 存储，通过 `halcon_last_error()` 查询
- **枚举映射**：Rust 枚举 ↔ `u32` 整数
- **内存管理**：每种类型有对应的 `_free()` 函数
- **头文件自动生成**：`cbindgen` 在构建时自动生成 `halcon_ffi.h`

---

## 8. SwiftUI 前端 (`VisionInspect`)

### 界面布局

三栏深色主题界面：

- **左侧**：Pipeline 节点树（Camera Input → Preprocessing → Detection → Output）
- **中央**：图像视口 + ROI 绘制工具
- **右侧**：参数面板（阈值/形态学/检测设置）
- **顶部**：工具栏（Connect/Run/Stop/Open/Save/Export）
- **底部**：状态栏（FPS/PASS/FAIL/CPU/RAM）

### 已联通的功能

| 功能 | 状态 |
|------|------|
| 图像打开/保存 | 完整可用 |
| Pipeline 执行 | "Run All" 调用 Rust 后端 |
| 参数应用 | "Apply Changes" 推送到后端 |
| ROI 绘制 | 矩形/圆/多边形交互绘制 |
| 深度学习 | 模型加载/分类/检测/分割/异常检测 |
| 系统监控 | 执行时间/PASS率/ROI 计数 |

### Swift Bridge

- 8 种 Handle 类型（Image/Region/Contours/HomMat2D/Measure/NccModel/ShapeModel/Pipeline/DLModel）
- RAII 自动内存管理（`deinit` 调用 `_free()`）
- `HalconBridge` 单例封装所有 FFI 调用

---

## 9. 构建与运行

### 构建

```bash
# 构建 Rust + Swift
./scripts/build-app.sh

# 构建发布版
./scripts/build-app.sh release
```

### 运行

```bash
# 构建 → 打包 .app → 启动
./scripts/run-app.sh
```

### 测试

```bash
# 运行全部 332 个测试
cargo test

# 运行特定 crate 测试
cargo test -p halcon-core
cargo test -p halcon-imgproc
cargo test -p halcon-deep-learning
```

### 深度学习后端选择

```bash
# 默认：ONNX Runtime CPU
cargo build

# NVIDIA CUDA
cargo build --features onnx-cuda

# Apple CoreML (Neural Engine)
cargo build --features onnx-coreml

# Apple MLX 原生
cargo build --features mlx
```

---

## 10. 依赖关系

| Crate | 版本 | 用途 |
|-------|------|------|
| `thiserror` | 2 | 错误类型派生 |
| `serde` | 1 | 序列化/反序列化 |
| `rayon` | 1.10 | 并行计算（已声明） |
| `nalgebra` | 0.33 | 线性代数（HomMat2D） |
| `image` | 0.25 | 纯 Rust 图像 I/O |
| `opencv` | 0.93 | 计算机视觉算法 |
| `cbindgen` | 0.28 | C 头文件自动生成 |
| `rxing` | 0.6 | 纯 Rust 条码解码 |
| `ort` | 2.0.0-rc | ONNX Runtime 绑定 |
| `ndarray` | 0.17 | N 维数组（DL 推理） |
| `mlx-rs` | 0.25 | Apple MLX 绑定（可选） |
| `serde_json` | 1 | JSON 序列化 |
| `base64` | 0.22 | 图像数据编码 |
