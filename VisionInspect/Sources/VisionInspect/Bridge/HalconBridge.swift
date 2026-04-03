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
}
