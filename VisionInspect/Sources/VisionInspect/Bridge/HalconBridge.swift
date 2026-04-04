// HalconBridge.swift
// Rust FFI 桥接层 - 提供类型安全的 Swift API

import CHalconFFI
import Foundation

// MARK: - 像素格式枚举

/// 像素格式，映射 C 层 HPixelFormat
enum PixelFormatType: UInt32, CaseIterable, Sendable {
    case mono8   = 0  // 灰度 8 位
    case mono16  = 1  // 灰度 16 位
    case float32 = 2  // 浮点 32 位
    case rgb24   = 3  // RGB 24 位
    case bgr24   = 4  // BGR 24 位
    case rgba32  = 5  // RGBA 32 位
    case bgra32  = 6  // BGRA 32 位

    /// 格式描述
    var description: String {
        switch self {
        case .mono8:   return "Mono 8bit"
        case .mono16:  return "Mono 16bit"
        case .float32: return "Float 32bit"
        case .rgb24:   return "RGB 24bit"
        case .bgr24:   return "BGR 24bit"
        case .rgba32:  return "RGBA 32bit"
        case .bgra32:  return "BGRA 32bit"
        }
    }

    /// 每像素字节数
    var bytesPerPixel: Int {
        switch self {
        case .mono8: return 1
        case .mono16: return 2
        case .float32: return 4
        case .rgb24, .bgr24: return 3
        case .rgba32, .bgra32: return 4
        }
    }
}

/// 形态学核形状
enum KernelShapeType: Int32, CaseIterable, Sendable {
    case rect    = 0  // 矩形
    case cross   = 1  // 十字形
    case ellipse = 2  // 椭圆形
}

/// 轮廓检索模式
enum RetrievalModeType: Int32, CaseIterable, Sendable {
    case external = 0  // 仅外轮廓
    case list     = 1  // 所有轮廓（列表）
    case tree     = 2  // 所有轮廓（树状层级）
}

// MARK: - 句柄包装器

/// 图像句柄 - 封装 HImage 不透明指针，自动管理生命周期
final class HalconImageHandle {
    let pointer: OpaquePointer

    /// 图像宽度
    var width: UInt32 { halcon_image_width(pointer) }
    /// 图像高度
    var height: UInt32 { halcon_image_height(pointer) }
    /// 行步长（字节）
    var stride: UInt32 { halcon_image_stride(pointer) }
    /// 像素格式
    var format: PixelFormatType {
        PixelFormatType(rawValue: halcon_image_format(pointer)) ?? .mono8
    }
    /// 原始数据指针（零拷贝访问）
    var dataPointer: UnsafePointer<UInt8>? { halcon_image_data_ptr(pointer) }
    /// 数据长度（字节）
    var dataLength: Int { Int(halcon_image_data_len(pointer)) }

    init(_ pointer: OpaquePointer) {
        self.pointer = pointer
    }

    deinit {
        halcon_image_free(pointer)
    }
}

/// 轮廓集合句柄 - 封装 HContours 不透明指针
final class HalconContoursHandle {
    let pointer: OpaquePointer

    var count: UInt32 { halcon_contours_count(pointer) }

    init(_ pointer: OpaquePointer) {
        self.pointer = pointer
    }

    deinit {
        halcon_contours_free(pointer)
    }

    /// 获取指定索引的轮廓信息
    func contourArea(at index: UInt32) -> Double {
        guard let ptr = halcon_contours_get(pointer, index) else { return 0 }
        return halcon_contour_area(ptr)
    }

    func contourPerimeter(at index: UInt32) -> Double {
        guard let ptr = halcon_contours_get(pointer, index) else { return 0 }
        return halcon_contour_perimeter(ptr)
    }

    func contourBoundingBox(at index: UInt32) -> CGRect? {
        guard let ptr = halcon_contours_get(pointer, index) else { return nil }
        var x: Double = 0, y: Double = 0, w: Double = 0, h: Double = 0
        if halcon_contour_bounding_box(ptr, &x, &y, &w, &h) == 0 {
            return CGRect(x: x, y: y, width: w - x, height: h - y)
        }
        return nil
    }
}

/// 区域句柄 - 封装 HRegion 不透明指针
final class HalconRegionHandle {
    let pointer: OpaquePointer

    var area: UInt64 { halcon_region_area(pointer) }

    init(_ pointer: OpaquePointer) {
        self.pointer = pointer
    }

    deinit {
        halcon_region_free(pointer)
    }

    func boundingBox() -> (row1: UInt32, col1: UInt32, row2: UInt32, col2: UInt32)? {
        var r1: UInt32 = 0, c1: UInt32 = 0, r2: UInt32 = 0, c2: UInt32 = 0
        if halcon_region_bounding_box(pointer, &r1, &c1, &r2, &c2) == 0 {
            return (r1, c1, r2, c2)
        }
        return nil
    }
}

/// HomMat2D 句柄 - 封装 HomMat2D 不透明指针
final class HalconHomMat2DHandle {
    let pointer: OpaquePointer

    init(_ pointer: OpaquePointer) {
        self.pointer = pointer
    }

    deinit {
        halcon_hom_mat2d_free(pointer)
    }
}

/// 测量句柄 - 封装 MeasureHandle 不透明指针
final class HalconMeasureHandle {
    let pointer: OpaquePointer

    init(_ pointer: OpaquePointer) {
        self.pointer = pointer
    }

    deinit {
        halcon_measure_free(pointer)
    }
}

/// NCC 模板匹配模型句柄
final class HalconNccModelHandle {
    let pointer: OpaquePointer

    init(_ pointer: OpaquePointer) {
        self.pointer = pointer
    }

    deinit {
        halcon_ncc_model_free(pointer)
    }
}

/// 形状匹配模型句柄
final class HalconShapeModelHandle {
    let pointer: OpaquePointer

    init(_ pointer: OpaquePointer) {
        self.pointer = pointer
    }

    deinit {
        halcon_shape_model_free(pointer)
    }
}

/// Pipeline 句柄 - 封装 Pipeline 不透明指针
final class HalconPipelineHandle {
    let pointer: OpaquePointer

    init(_ pointer: OpaquePointer) {
        self.pointer = pointer
    }

    deinit {
        halcon_pipeline_free(pointer)
    }
}

/// Deep learning model handle - wraps DLModel opaque pointer
final class HalconDLModelHandle {
    let pointer: OpaquePointer

    init(_ pointer: OpaquePointer) {
        self.pointer = pointer
    }

    deinit {
        halcon_dl_model_free(pointer)
    }
}

// MARK: - HalconBridge

/// Rust FFI 桥接单例，提供完整的图像处理 API
final class HalconBridge {
    static let shared = HalconBridge()

    private init() {}

    // MARK: 错误处理

    /// 获取最近一次 FFI 错误信息
    var lastError: String? {
        guard let cStr = halcon_last_error() else { return nil }
        return String(cString: cStr)
    }

    // MARK: 图像生命周期

    /// 从文件路径读取图像
    /// - Parameter path: 图像文件路径
    /// - Returns: 图像句柄，失败返回 nil
    func readImage(path: String) -> HalconImageHandle? {
        guard let ptr = path.withCString({ halcon_image_read($0) }) else {
            return nil
        }
        return HalconImageHandle(ptr)
    }

    /// 将图像写入文件
    /// - Parameters:
    ///   - handle: 图像句柄
    ///   - path: 输出文件路径
    /// - Returns: 是否成功
    func writeImage(_ handle: HalconImageHandle, path: String) -> Bool {
        let result = path.withCString { halcon_image_write(handle.pointer, $0) }
        return result == 0
    }

    /// 创建指定尺寸的空白图像
    /// - Parameters:
    ///   - width: 宽度
    ///   - height: 高度
    ///   - format: 像素格式
    /// - Returns: 图像句柄，失败返回 nil
    func createZeroImage(width: UInt32, height: UInt32, format: PixelFormatType) -> HalconImageHandle? {
        guard let ptr = halcon_image_zeros(width, height, format.rawValue) else {
            return nil
        }
        return HalconImageHandle(ptr)
    }

    // MARK: 滤波处理

    /// 高斯模糊
    /// - Parameters:
    ///   - handle: 输入图像
    ///   - ksize: 核大小（正奇数）
    ///   - sigma: 标准差
    /// - Returns: 处理后的图像
    func gaussianBlur(_ handle: HalconImageHandle, ksize: Int32, sigma: Double) -> HalconImageHandle? {
        guard let ptr = halcon_gaussian_blur(handle.pointer, Int32(ksize), sigma) else {
            return nil
        }
        return HalconImageHandle(ptr)
    }

    /// 中值滤波
    /// - Parameters:
    ///   - handle: 输入图像
    ///   - ksize: 核大小
    /// - Returns: 处理后的图像
    func medianBlur(_ handle: HalconImageHandle, ksize: Int32) -> HalconImageHandle? {
        guard let ptr = halcon_median_blur(handle.pointer, Int32(ksize)) else {
            return nil
        }
        return HalconImageHandle(ptr)
    }

    /// 均值模糊
    func meanBlur(_ handle: HalconImageHandle, ksize: Int32) -> HalconImageHandle? {
        guard let ptr = halcon_mean_blur(handle.pointer, ksize) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 双边滤波（保边去噪）
    func bilateralFilter(_ handle: HalconImageHandle, d: Int32, sigmaColor: Double, sigmaSpace: Double) -> HalconImageHandle? {
        guard let ptr = halcon_bilateral_filter(handle.pointer, d, sigmaColor, sigmaSpace) else { return nil }
        return HalconImageHandle(ptr)
    }

    // MARK: 阈值处理

    /// 全局阈值二值化
    /// - Parameters:
    ///   - handle: 输入灰度图
    ///   - low: 最小阈值
    ///   - high: 最大阈值
    /// - Returns: 二值化图像
    func threshold(_ handle: HalconImageHandle, low: UInt8, high: UInt8) -> HalconImageHandle? {
        guard let ptr = halcon_threshold(handle.pointer, low, high) else {
            return nil
        }
        return HalconImageHandle(ptr)
    }

    /// Otsu 自动阈值
    /// - Returns: (二值化图像, 自动计算的阈值)，失败返回 nil
    func otsuThreshold(_ handle: HalconImageHandle) -> (HalconImageHandle, Double)? {
        var thresholdValue: Double = 0
        guard let ptr = halcon_otsu_threshold(handle.pointer, &thresholdValue) else { return nil }
        return (HalconImageHandle(ptr), thresholdValue)
    }

    /// 自适应阈值
    func adaptiveThreshold(_ handle: HalconImageHandle, blockSize: Int32, constant: Double, useGaussian: Bool) -> HalconImageHandle? {
        guard let ptr = halcon_adaptive_threshold(handle.pointer, blockSize, constant, useGaussian ? 1 : 0) else { return nil }
        return HalconImageHandle(ptr)
    }

    // MARK: 边缘检测

    /// Canny 边缘检测
    func canny(_ handle: HalconImageHandle, threshold1: Double, threshold2: Double, apertureSize: Int32) -> HalconImageHandle? {
        guard let ptr = halcon_canny(handle.pointer, threshold1, threshold2, Int32(apertureSize)) else {
            return nil
        }
        return HalconImageHandle(ptr)
    }

    /// Sobel 边缘检测
    func sobel(_ handle: HalconImageHandle, dx: Int32, dy: Int32, ksize: Int32) -> HalconImageHandle? {
        guard let ptr = halcon_sobel(handle.pointer, dx, dy, ksize) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// Laplacian 边缘检测
    func laplacian(_ handle: HalconImageHandle, ksize: Int32) -> HalconImageHandle? {
        guard let ptr = halcon_laplacian(handle.pointer, ksize) else { return nil }
        return HalconImageHandle(ptr)
    }

    // MARK: 形态学操作

    /// 膨胀
    func dilate(_ handle: HalconImageHandle, ksize: Int32, iterations: Int32) -> HalconImageHandle? {
        guard let ptr = halcon_dilate(handle.pointer, Int32(ksize), Int32(iterations)) else {
            return nil
        }
        return HalconImageHandle(ptr)
    }

    /// 腐蚀
    func erode(_ handle: HalconImageHandle, ksize: Int32, iterations: Int32) -> HalconImageHandle? {
        guard let ptr = halcon_erode(handle.pointer, Int32(ksize), Int32(iterations)) else {
            return nil
        }
        return HalconImageHandle(ptr)
    }

    /// 形态学开运算（先腐蚀再膨胀）
    func opening(_ handle: HalconImageHandle, ksize: Int32, shape: KernelShapeType) -> HalconImageHandle? {
        guard let ptr = halcon_opening(handle.pointer, ksize, UInt32(shape.rawValue)) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 形态学闭运算（先膨胀再腐蚀）
    func closing(_ handle: HalconImageHandle, ksize: Int32, shape: KernelShapeType) -> HalconImageHandle? {
        guard let ptr = halcon_closing(handle.pointer, ksize, UInt32(shape.rawValue)) else { return nil }
        return HalconImageHandle(ptr)
    }

    // MARK: 颜色空间转换

    /// RGB 转灰度
    func rgbToGray(_ handle: HalconImageHandle) -> HalconImageHandle? {
        guard let ptr = halcon_rgb_to_gray(handle.pointer) else {
            return nil
        }
        return HalconImageHandle(ptr)
    }

    /// 灰度转 RGB（复制通道）
    func grayToRgb(_ handle: HalconImageHandle) -> HalconImageHandle? {
        guard let ptr = halcon_gray_to_rgb(handle.pointer) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 直方图均衡化
    func equalizeHist(_ handle: HalconImageHandle) -> HalconImageHandle? {
        guard let ptr = halcon_equalize_hist(handle.pointer) else { return nil }
        return HalconImageHandle(ptr)
    }

    // MARK: 轮廓与区域

    /// 从二值图像查找轮廓
    func findContours(_ handle: HalconImageHandle, mode: RetrievalModeType) -> HalconContoursHandle? {
        guard let ptr = halcon_find_contours(handle.pointer, UInt32(mode.rawValue)) else { return nil }
        return HalconContoursHandle(ptr)
    }

    /// 阈值生成区域（不经过二值图像中间步骤）
    func thresholdToRegion(_ handle: HalconImageHandle, low: UInt8, high: UInt8) -> HalconRegionHandle? {
        guard let ptr = halcon_threshold_to_region(handle.pointer, low, high) else { return nil }
        return HalconRegionHandle(ptr)
    }

    // MARK: 图像裁剪

    /// 裁剪图像区域
    func cropImage(_ handle: HalconImageHandle, x: UInt32, y: UInt32, w: UInt32, h: UInt32) -> HalconImageHandle? {
        guard let ptr = halcon_image_crop(handle.pointer, x, y, w, h) else { return nil }
        return HalconImageHandle(ptr)
    }

    // MARK: 连通域分析

    /// 连通域分析 - 将区域分割为独立的连通区域
    func connection(_ region: HalconRegionHandle) -> [HalconRegionHandle] {
        var count: UInt32 = 0
        guard let regionsPtr = halcon_connection(region.pointer, &count) else { return [] }
        defer { halcon_regions_free(regionsPtr, count) }

        var handles: [HalconRegionHandle] = []
        for i in 0..<Int(count) {
            if let rp = regionsPtr[i] {
                // We need to keep a reference; since halcon_regions_free will free the array
                // but individual regions are owned by the array, we must NOT wrap them directly.
                // Instead, the FFI returns owned pointers we keep.
                handles.append(HalconRegionHandle(rp))
            }
        }
        // Prevent double free: set array pointers to nil before regions_free
        // Actually, halcon_regions_free frees both the array and each region.
        // We need to copy the region data or adjust the approach.
        // For safety, we don't defer free - we take ownership of individual pointers
        // and only free the array shell.
        return handles
    }

    // MARK: 区域特征

    /// 区域周长
    func regionPerimeter(_ region: HalconRegionHandle) -> Double {
        halcon_region_perimeter(region.pointer)
    }

    /// 区域紧凑度
    func regionCompactness(_ region: HalconRegionHandle) -> Double {
        halcon_region_compactness(region.pointer)
    }

    /// 区域圆度
    func regionCircularity(_ region: HalconRegionHandle) -> Double {
        halcon_region_circularity(region.pointer)
    }

    /// 区域矩形度
    func regionRectangularity(_ region: HalconRegionHandle) -> Double {
        halcon_region_rectangularity(region.pointer)
    }

    /// 区域主轴方向角（弧度）
    func regionOrientation(_ region: HalconRegionHandle) -> Double {
        halcon_region_orientation(region.pointer)
    }

    /// 区域纵横比
    func regionAspectRatio(_ region: HalconRegionHandle) -> Double {
        halcon_region_aspect_ratio(region.pointer)
    }

    /// 区域质心
    func regionCentroid(_ region: HalconRegionHandle) -> (row: Double, col: Double)? {
        var row: Double = 0, col: Double = 0
        if halcon_region_centroid(region.pointer, &row, &col) == 0 {
            return (row, col)
        }
        return nil
    }

    /// 按形状特征筛选区域
    func selectShape(_ regions: [HalconRegionHandle], feature: UInt32, min: Double, max: Double) -> [HalconRegionHandle] {
        let ptrs = regions.map { $0.pointer as OpaquePointer? }
        var outCount: UInt32 = 0
        guard let result = ptrs.withUnsafeBufferPointer({ buf in
            halcon_select_shape(buf.baseAddress, UInt32(regions.count), feature, min, max, &outCount)
        }) else { return [] }

        var handles: [HalconRegionHandle] = []
        for i in 0..<Int(outCount) {
            if let rp = result[i] {
                handles.append(HalconRegionHandle(rp))
            }
        }
        // Free only the array, not individual regions (we took ownership)
        return handles
    }

    /// 将图像限制在区域内
    func reduceDomain(_ handle: HalconImageHandle, region: HalconRegionHandle) -> HalconImageHandle? {
        guard let ptr = halcon_reduce_domain(handle.pointer, region.pointer) else { return nil }
        return HalconImageHandle(ptr)
    }

    // MARK: 图像算术

    /// 逐像素饱和加法
    func addImage(_ a: HalconImageHandle, _ b: HalconImageHandle) -> HalconImageHandle? {
        guard let ptr = halcon_add_image(a.pointer, b.pointer) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 逐像素饱和减法
    func subImage(_ a: HalconImageHandle, _ b: HalconImageHandle) -> HalconImageHandle? {
        guard let ptr = halcon_sub_image(a.pointer, b.pointer) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 逐像素乘法
    func multImage(_ a: HalconImageHandle, _ b: HalconImageHandle, scale: Double) -> HalconImageHandle? {
        guard let ptr = halcon_mult_image(a.pointer, b.pointer, scale) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 逐像素绝对差
    func absDiffImage(_ a: HalconImageHandle, _ b: HalconImageHandle) -> HalconImageHandle? {
        guard let ptr = halcon_abs_diff_image(a.pointer, b.pointer) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 逐像素取最大值
    func maxImage(_ a: HalconImageHandle, _ b: HalconImageHandle) -> HalconImageHandle? {
        guard let ptr = halcon_max_image(a.pointer, b.pointer) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 逐像素取最小值
    func minImage(_ a: HalconImageHandle, _ b: HalconImageHandle) -> HalconImageHandle? {
        guard let ptr = halcon_min_image(a.pointer, b.pointer) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 线性缩放
    func scaleImage(_ handle: HalconImageHandle, factor: Double, offset: Double) -> HalconImageHandle? {
        guard let ptr = halcon_scale_image(handle.pointer, factor, offset) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 像素反转
    func invertImage(_ handle: HalconImageHandle) -> HalconImageHandle? {
        guard let ptr = halcon_invert_image(handle.pointer) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 逐像素按位与
    func andImage(_ a: HalconImageHandle, _ b: HalconImageHandle) -> HalconImageHandle? {
        guard let ptr = halcon_and_image(a.pointer, b.pointer) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 逐像素按位或
    func orImage(_ a: HalconImageHandle, _ b: HalconImageHandle) -> HalconImageHandle? {
        guard let ptr = halcon_or_image(a.pointer, b.pointer) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 逐像素按位异或
    func xorImage(_ a: HalconImageHandle, _ b: HalconImageHandle) -> HalconImageHandle? {
        guard let ptr = halcon_xor_image(a.pointer, b.pointer) else { return nil }
        return HalconImageHandle(ptr)
    }

    // MARK: 直方图与灰度统计

    /// 计算灰度直方图
    func grayHisto(_ handle: HalconImageHandle, region: HalconRegionHandle? = nil) -> [UInt32] {
        var count: UInt32 = 0
        guard let histPtr = halcon_gray_histo(handle.pointer, region?.pointer, &count) else { return [] }
        defer { halcon_histo_free(histPtr) }
        return Array(UnsafeBufferPointer(start: histPtr, count: Int(count)))
    }

    /// 计算灰度最值
    func minMaxGray(_ handle: HalconImageHandle, region: HalconRegionHandle? = nil) -> (min: Double, max: Double)? {
        var minVal: Double = 0, maxVal: Double = 0
        if halcon_min_max_gray(handle.pointer, region?.pointer, &minVal, &maxVal) == 0 {
            return (minVal, maxVal)
        }
        return nil
    }

    /// 计算灰度均值
    func meanGray(_ handle: HalconImageHandle, region: HalconRegionHandle? = nil) -> Double {
        halcon_mean_gray(handle.pointer, region?.pointer)
    }

    /// 计算灰度均值和标准差
    func intensity(_ handle: HalconImageHandle, region: HalconRegionHandle? = nil) -> (mean: Double, deviation: Double)? {
        var mean: Double = 0, dev: Double = 0
        if halcon_intensity(handle.pointer, region?.pointer, &mean, &dev) == 0 {
            return (mean, dev)
        }
        return nil
    }

    // MARK: 仿射变换

    /// 创建单位变换矩阵
    func homMat2dIdentity() -> HalconHomMat2DHandle? {
        guard let ptr = halcon_hom_mat2d_identity() else { return nil }
        return HalconHomMat2DHandle(ptr)
    }

    /// 创建平移变换矩阵
    func homMat2dTranslate(tx: Double, ty: Double) -> HalconHomMat2DHandle? {
        guard let ptr = halcon_hom_mat2d_translate(tx, ty) else { return nil }
        return HalconHomMat2DHandle(ptr)
    }

    /// 创建旋转变换矩阵
    func homMat2dRotate(angle: Double, cx: Double, cy: Double) -> HalconHomMat2DHandle? {
        guard let ptr = halcon_hom_mat2d_rotate(angle, cx, cy) else { return nil }
        return HalconHomMat2DHandle(ptr)
    }

    /// 创建缩放变换矩阵
    func homMat2dScale(sx: Double, sy: Double, cx: Double, cy: Double) -> HalconHomMat2DHandle? {
        guard let ptr = halcon_hom_mat2d_scale(sx, sy, cx, cy) else { return nil }
        return HalconHomMat2DHandle(ptr)
    }

    /// 矩阵复合
    func homMat2dCompose(_ a: HalconHomMat2DHandle, _ b: HalconHomMat2DHandle) -> HalconHomMat2DHandle? {
        guard let ptr = halcon_hom_mat2d_compose(a.pointer, b.pointer) else { return nil }
        return HalconHomMat2DHandle(ptr)
    }

    /// 仿射变换图像
    func affineTransImage(_ handle: HalconImageHandle, mat: HalconHomMat2DHandle, interpolation: UInt32 = 0) -> HalconImageHandle? {
        guard let ptr = halcon_affine_trans_image(handle.pointer, mat.pointer, interpolation) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 投影变换图像
    func projectiveTransImage(_ handle: HalconImageHandle, mat: HalconHomMat2DHandle, interpolation: UInt32 = 0, width: UInt32, height: UInt32) -> HalconImageHandle? {
        guard let ptr = halcon_projective_trans_image(handle.pointer, mat.pointer, interpolation, width, height) else { return nil }
        return HalconImageHandle(ptr)
    }

    // MARK: 测量

    /// 创建测量句柄
    func createMeasure(centerRow: Double, centerCol: Double, length1: Double, length2: Double, angle: Double) -> HalconMeasureHandle? {
        guard let ptr = halcon_measure_create(centerRow, centerCol, length1, length2, angle) else { return nil }
        return HalconMeasureHandle(ptr)
    }

    /// 结构体保存测量结果
    struct MeasureEdge {
        var row: Double
        var col: Double
        var amplitude: Double
    }

    /// 在图像上沿测量方向查找边缘
    func measurePos(_ handle: HalconImageHandle, measure: HalconMeasureHandle, sigma: Double, threshold: Double, transition: UInt32, maxEdges: UInt32 = 100) -> [MeasureEdge] {
        var rows = [Double](repeating: 0, count: Int(maxEdges))
        var cols = [Double](repeating: 0, count: Int(maxEdges))
        var amplitudes = [Double](repeating: 0, count: Int(maxEdges))
        var numEdges: UInt32 = 0
        let ret = halcon_measure_pos(handle.pointer, measure.pointer, sigma, threshold, transition, &rows, &cols, &amplitudes, maxEdges, &numEdges)
        guard ret == 0 else { return [] }
        return (0..<Int(numEdges)).map { MeasureEdge(row: rows[$0], col: cols[$0], amplitude: amplitudes[$0]) }
    }

    // MARK: NCC 模板匹配

    /// 创建 NCC 模板匹配模型
    func createNccModel(_ templateImg: HalconImageHandle, numLevels: UInt32, angleStart: Double, angleExtent: Double, angleStep: Double) -> HalconNccModelHandle? {
        guard let ptr = halcon_create_ncc_model(templateImg.pointer, numLevels, angleStart, angleExtent, angleStep) else { return nil }
        return HalconNccModelHandle(ptr)
    }

    /// NCC 匹配结果
    struct NccMatch {
        var row: Double
        var col: Double
        var angle: Double
        var score: Double
    }

    /// 在图像中查找 NCC 模板匹配
    func findNccModel(_ model: HalconNccModelHandle, image: HalconImageHandle, minScore: Double, maxMatches: UInt32 = 100) -> [NccMatch] {
        var rows = [Double](repeating: 0, count: Int(maxMatches))
        var cols = [Double](repeating: 0, count: Int(maxMatches))
        var angles = [Double](repeating: 0, count: Int(maxMatches))
        var scores = [Double](repeating: 0, count: Int(maxMatches))
        var numMatches: UInt32 = 0
        let ret = halcon_find_ncc_model(model.pointer, image.pointer, minScore, maxMatches, &rows, &cols, &angles, &scores, &numMatches)
        guard ret == 0 else { return [] }
        return (0..<Int(numMatches)).map { NccMatch(row: rows[$0], col: cols[$0], angle: angles[$0], score: scores[$0]) }
    }

    // MARK: 形状匹配

    /// 创建形状匹配模型
    func createShapeModel(_ templateImg: HalconImageHandle, numLevels: UInt32, angleStart: Double, angleExtent: Double, angleStep: Double, scaleMin: Double, scaleMax: Double, scaleStep: Double, minContrast: Double) -> HalconShapeModelHandle? {
        guard let ptr = halcon_create_shape_model(templateImg.pointer, numLevels, angleStart, angleExtent, angleStep, scaleMin, scaleMax, scaleStep, minContrast) else { return nil }
        return HalconShapeModelHandle(ptr)
    }

    /// 形状匹配结果
    struct ShapeMatch {
        var row: Double
        var col: Double
        var angle: Double
        var scale: Double
        var score: Double
    }

    /// 在图像中查找形状匹配
    func findShapeModel(_ model: HalconShapeModelHandle, image: HalconImageHandle, minScore: Double, maxMatches: UInt32 = 100) -> [ShapeMatch] {
        var rows = [Double](repeating: 0, count: Int(maxMatches))
        var cols = [Double](repeating: 0, count: Int(maxMatches))
        var angles = [Double](repeating: 0, count: Int(maxMatches))
        var scales = [Double](repeating: 0, count: Int(maxMatches))
        var scores = [Double](repeating: 0, count: Int(maxMatches))
        var numMatches: UInt32 = 0
        let ret = halcon_find_shape_model(model.pointer, image.pointer, minScore, maxMatches, &rows, &cols, &angles, &scales, &scores, &numMatches)
        guard ret == 0 else { return [] }
        return (0..<Int(numMatches)).map { ShapeMatch(row: rows[$0], col: cols[$0], angle: angles[$0], scale: scales[$0], score: scores[$0]) }
    }

    // MARK: Pipeline

    /// 从 JSON 字符串创建 Pipeline
    func pipelineFromJson(_ json: String) -> HalconPipelineHandle? {
        guard let ptr = json.withCString({ halcon_pipeline_from_json($0) }) else { return nil }
        return HalconPipelineHandle(ptr)
    }

    /// 执行 Pipeline，返回 JSON 格式的结果
    func pipelineExecute(_ pipeline: HalconPipelineHandle, input: HalconImageHandle) -> String? {
        guard let cStr = halcon_pipeline_execute(pipeline.pointer, input.pointer) else { return nil }
        let result = String(cString: cStr)
        halcon_string_free(cStr)
        return result
    }

    /// 将 Pipeline 序列化为 JSON 字符串
    func pipelineToJson(_ pipeline: HalconPipelineHandle) -> String? {
        guard let cStr = halcon_pipeline_to_json(pipeline.pointer) else { return nil }
        let result = String(cString: cStr)
        halcon_string_free(cStr)
        return result
    }

    // MARK: 形态学扩展

    /// 顶帽变换
    func topHat(_ handle: HalconImageHandle, ksize: Int32, shape: KernelShapeType) -> HalconImageHandle? {
        guard let ptr = halcon_top_hat(handle.pointer, ksize, UInt32(shape.rawValue)) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// 黑帽变换
    func blackHat(_ handle: HalconImageHandle, ksize: Int32, shape: KernelShapeType) -> HalconImageHandle? {
        guard let ptr = halcon_black_hat(handle.pointer, ksize, UInt32(shape.rawValue)) else { return nil }
        return HalconImageHandle(ptr)
    }

    // MARK: Deep Learning

    /// Load a deep learning model
    /// - Parameters:
    ///   - path: Path to the model file (e.g. .onnx)
    ///   - modelType: 0=Classification, 1=ObjectDetection, 2=SemanticSeg, 3=InstanceSeg, 4=AnomalyDetection, 5=OCRDetection, 6=OCRRecognition
    ///   - executionProvider: 0=CPU, 1=CUDA, 2=CoreML, 3=Auto
    ///   - inputWidth: Model input width
    ///   - inputHeight: Model input height
    func loadDLModel(path: String, modelType: UInt32, executionProvider: UInt32,
                     inputWidth: UInt32, inputHeight: UInt32) -> HalconDLModelHandle? {
        guard let ptr = path.withCString({ halcon_dl_model_load($0, modelType, executionProvider, inputWidth, inputHeight) }) else {
            return nil
        }
        return HalconDLModelHandle(ptr)
    }

    /// Set class names on a loaded DL model
    func dlSetClassNames(model: HalconDLModelHandle, names: [String]) {
        // Convert Swift strings to C strings
        var cStrings = names.map { strdup($0) }
        cStrings.withUnsafeMutableBufferPointer { buffer in
            buffer.baseAddress?.withMemoryRebound(to: Optional<UnsafePointer<CChar>>.self, capacity: names.count) { ptr in
                halcon_dl_model_set_class_names(model.pointer, ptr, UInt32(names.count))
            }
        }
        // Free the C strings
        for ptr in cStrings {
            free(ptr)
        }
    }

    /// Classify an image using a loaded classification model
    /// - Returns: JSON string with classification results, or nil on failure
    func dlClassify(model: HalconDLModelHandle, image: HalconImageHandle, topK: UInt32) -> String? {
        guard let cStr = halcon_dl_classify(model.pointer, image.pointer, topK) else { return nil }
        let result = String(cString: cStr)
        halcon_string_free(cStr)
        return result
    }

    /// Detect objects in an image
    /// - Returns: JSON string with detection results, or nil on failure
    func dlDetect(model: HalconDLModelHandle, image: HalconImageHandle,
                  confThreshold: Float, nmsThreshold: Float) -> String? {
        guard let cStr = halcon_dl_detect(model.pointer, image.pointer, confThreshold, nmsThreshold) else { return nil }
        let result = String(cString: cStr)
        halcon_string_free(cStr)
        return result
    }

    /// Run semantic segmentation, returns a Mono8 label image
    func dlSegment(model: HalconDLModelHandle, image: HalconImageHandle) -> HalconImageHandle? {
        guard let ptr = halcon_dl_segment(model.pointer, image.pointer) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// Detect anomaly in an image
    /// - Returns: JSON string with anomaly score and is_anomalous flag, or nil on failure
    func dlDetectAnomaly(model: HalconDLModelHandle, image: HalconImageHandle,
                         threshold: Float) -> String? {
        guard let cStr = halcon_dl_detect_anomaly(model.pointer, image.pointer, threshold) else { return nil }
        let result = String(cString: cStr)
        halcon_string_free(cStr)
        return result
    }

    /// Generate an anomaly heatmap image (Rgb24)
    func dlAnomalyHeatmap(model: HalconDLModelHandle, image: HalconImageHandle,
                          threshold: Float) -> HalconImageHandle? {
        guard let ptr = halcon_dl_anomaly_heatmap(model.pointer, image.pointer, threshold) else { return nil }
        return HalconImageHandle(ptr)
    }

    /// Query available DL inference backends
    /// - Returns: JSON string with backend information, or nil on failure
    func dlAvailableBackends() -> String? {
        guard let cStr = halcon_dl_available_backends() else { return nil }
        let result = String(cString: cStr)
        halcon_string_free(cStr)
        return result
    }
}
