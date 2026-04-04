# Rust-Halcon PRD (Product Requirements Document)

## 项目目标

构建一套完整的 Rust 机器视觉库（对标 MVTec HALCON），配合 SwiftUI macOS 前端，覆盖工业视觉检测的全部核心功能。

## 已实现模块

| 模块 | 状态 | 位置 |
|------|------|------|
| 核心数据结构 (HImage, HRegion, HContour, 几何图元) | 完成 | halcon-core |
| 图像 I/O (PNG/JPEG/BMP/TIFF/WebP) | 完成 | halcon-io |
| 滤波 (Gaussian/Median/Mean/Bilateral) | 完成 | halcon-imgproc/filter |
| 阈值 (Global/Otsu/Adaptive) | 完成 | halcon-imgproc/threshold |
| 边缘检测 (Canny/Sobel/Laplacian) | 完成 | halcon-imgproc/edge |
| 形态学 (Dilate/Erode/Open/Close/TopHat/BlackHat) | 完成 | halcon-imgproc/morphology |
| 轮廓查找 (findContours) | 完成 | halcon-imgproc/contours |
| 几何拟合 (最小二乘直线/圆) | 完成 | halcon-core/geometry |
| 颜色转换 (RGB↔Gray, 直方图均衡化) | 完成 | halcon-io, halcon-imgproc |
| FFI 层 (34 个 C 函数) | 完成 | halcon-ffi |
| SwiftUI 前端壳 (三栏布局, 文件打开/保存) | 完成 | VisionInspect |

## 实现路线图

### Phase 1: 连通域/Blob 分析 + 图像算术 + 直方图分析

**优先级：最高** — 这是工业视觉的 "Hello World"，完成后可跑通 threshold → connection → select_shape 标准流程。

#### 1.1 连通域分析 (Connected Components)
- `connection(region) -> Vec<HRegion>`: RLE 游程编码上的连通域标记
- `select_shape(regions, features, min, max) -> Vec<HRegion>`: 按形状特征筛选
  - 特征：area, compactness, circularity, rectangularity, orientation, aspect_ratio, moments
- `reduce_domain(image, region) -> HImage`: 将图像限制到区域

#### 1.2 图像算术
- `add_image`, `sub_image`, `mult_image`, `scale_image`, `invert_image`
- 位运算：`and_image`, `or_image`, `xor_image`
- `abs_diff_image`: 绝对差值（常用于背景减除）

#### 1.3 直方图分析
- `gray_histo(image, region) -> Vec<u32>`: 灰度直方图
- `min_max_gray(image, region) -> (f64, f64)`: 区域内最小/最大灰度
- `mean_gray(image, region) -> f64`: 区域内平均灰度
- `intensity(image, region) -> (f64, f64)`: 平均灰度 + 标准差

---

### Phase 2: 仿射/投影变换 + 1D 测量工具 (Caliper)

**依赖 Phase 1**（灰度剖面、直方图）

#### 2.1 仿射变换
- `HomMat2D` 类型（基于 nalgebra::Matrix3）
- 构建函数：`identity`, `rotate`, `translate`, `scale`, `compose`
- 变换函数：`affine_trans_image`, `affine_trans_region`, `affine_trans_contour`
- `projective_trans_image`（透视校正）

#### 2.2 1D 测量 / Caliper
- `MeasureHandle` — 矩形 ROI 内沿指定方向扫描灰度剖面
- `measure_pos` — 查找单个边缘过渡点（亚像素精度）
- `measure_pairs` — 查找边缘对（测量宽度/间距）
- Gaussian 平滑导数 + 零交叉定位

---

### Phase 3: 模板匹配 (NCC + Shape-Based Matching)

**依赖 Phase 2**（仿射变换用于旋转/缩放匹配）

#### 3.1 NCC 模板匹配
- `create_ncc_model` / `find_ncc_model` — 归一化互相关匹配
- 支持旋转范围、金字塔加速

#### 3.2 Shape-Based Matching（核心特色）
- `create_shape_model` / `find_shape_model` — 基于边缘方向直方图的多级金字塔匹配
- `create_shape_model_xld` — 基于轮廓的模型（无需参考图像）
- 返回：位置、角度、缩放、得分
- 模型序列化（保存/加载）

---

### Phase 4: ROI 交互工具 (UI) + Pipeline 执行引擎

**依赖 Phase 1-3**（需要所有算子可调用）

#### 4.1 SwiftUI ROI 工具
- 矩形、旋转矩形、圆、直线、多边形绘制
- 拖拽/缩放控制点
- ROI ↔ HRegion FFI 转换

#### 4.2 Pipeline 引擎
- `PipelineNode` trait: `execute(&self, inputs) -> outputs`
- `Pipeline` 有向无环图，拓扑排序执行
- 序列化/反序列化（JSON）
- 内置算子节点覆盖所有已实现功能
- "Run All" 按钮真正执行 pipeline
- "Apply Changes" 按钮推送参数到后端

---

### Phase 5: 相机标定 + 条码/二维码识别

**依赖 Phase 2**（变换）

#### 5.1 相机标定
- `CameraParameters`（内参、畸变系数）
- `calibrate_cameras`（棋盘格/圆点阵标定）
- `image_to_world_plane` / `world_to_image` 坐标变换
- `undistort_image`

#### 5.2 条码/二维码
- `find_bar_code` / `decode_bar_code` (Code128, Code39, EAN, UPC)
- `find_qr_code` / `decode_qr_code`
- `find_data_matrix_code` / `decode_data_matrix_code`

---

### Phase 6: OCR + 分类器 + 系统监控

**依赖 Phase 1**（特征提取）、**Phase 4**（pipeline）

#### 6.1 OCR
- `OcrHandle` + `read_text` — 字符分割 + 特征提取 + 分类
- 预训练字体：OCR-A, OCR-B, dot-matrix
- 可选：ONNX 推理后端

#### 6.2 分类器
- `ClassifierMlp` / `ClassifierSvm` — 基于区域特征向量的训练/分类
- 特征：形状、灰度、纹理

#### 6.3 系统监控
- 每个算子执行计时
- CPU/GPU/RAM 实时显示
- FPS 计数器

---

### Phase 7: 3D 视觉 + 相机采集模拟

**依赖 Phase 5**（标定）

#### 7.1 3D 视觉
- `HImage3D` / 高度图支持
- 立体匹配 (StereoBM / StereoSGBM)
- 点云基础操作：读写 PLY，3D 包围盒

#### 7.2 相机采集
- `FrameGrabber` trait: `open`, `grab_image`, `close`
- `FileFrameGrabber` — 从文件夹读取图像序列模拟相机
- `GenICamFrameGrabber` stub
- SwiftUI 实时显示循环

---

## 架构规范

### 新增模块遵循的模式

**Rust 端：**
- 纯数据结构/算法 → 放 `halcon-core`（无 OpenCV 依赖）
- 依赖 OpenCV 的算法 → 放 `halcon-imgproc` 或新建专用 crate
- 所有公开函数返回 `HResult<T>`
- OpenCV 错误统一映射为 `HalconError::OpenCv(String)`

**FFI 层：**
- 不透明指针模式，`Box::into_raw` 导出 / `Box::from_raw` 释放
- `ffi_try!` / `ffi_try_val!` 宏处理错误 + panic 安全
- 枚举映射为 `u32`

**Swift 端：**
- Handle 类封装 `OpaquePointer`，`deinit` 自动释放
- `HalconBridge` 单例提供类型安全 API

### 预计总工期

| Phase | 预计工期 |
|-------|---------|
| Phase 1 | 2-3 周 |
| Phase 2 | 3-4 周 |
| Phase 3 | 4-5 周 |
| Phase 4 | 4-5 周 |
| Phase 5 | 3-4 周 |
| Phase 6 | 5-6 周 |
| Phase 7 | 6-8 周 |
| **合计** | **27-35 周** |
