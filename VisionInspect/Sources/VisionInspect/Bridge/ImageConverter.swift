// ImageConverter.swift
// 图像格式转换 - 将 HalconImageHandle 转换为 NSImage/CGImage 用于 SwiftUI 显示

import AppKit
import CoreGraphics
import Foundation

/// 图像转换器，负责将 Rust 侧图像数据转换为 macOS 可显示的格式
enum ImageConverter {

    // MARK: - 主转换接口

    /// 将 HalconImageHandle 转换为 NSImage（零拷贝路径）
    /// - Parameter handle: Rust 侧图像句柄
    /// - Returns: 可用于 SwiftUI Image 显示的 NSImage
    static func toNSImage(_ handle: HalconImageHandle) -> NSImage? {
        guard let cgImage = toCGImage(handle) else { return nil }
        let size = NSSize(
            width: CGFloat(handle.width),
            height: CGFloat(handle.height)
        )
        return NSImage(cgImage: cgImage, size: size)
    }

    /// 将 HalconImageHandle 转换为 CGImage
    /// - Parameter handle: Rust 侧图像句柄
    /// - Returns: CGImage，失败返回 nil
    static func toCGImage(_ handle: HalconImageHandle) -> CGImage? {
        guard let dataPtr = handle.dataPointer else { return nil }

        let width = Int(handle.width)
        let height = Int(handle.height)
        let stride = Int(handle.stride)
        let dataLength = handle.dataLength
        let format = handle.format

        // 根据像素格式确定 CGImage 参数
        let config = cgImageConfig(for: format, width: width, stride: stride)
        guard let config else { return nil }

        // 使用 CGDataProvider 包装原始指针（零拷贝）
        // 注意：数据生命周期由 HalconImageHandle 管理，
        // 调用方需确保 handle 在 CGImage 使用期间保持存活
        guard let dataProvider = CGDataProvider(
            dataInfo: nil,
            data: dataPtr,
            size: dataLength,
            releaseData: { _, _, _ in
                // 数据由 HalconImageHandle.deinit 释放，此处无需操作
            }
        ) else {
            return nil
        }

        return CGImage(
            width: width,
            height: height,
            bitsPerComponent: config.bitsPerComponent,
            bitsPerPixel: config.bitsPerPixel,
            bytesPerRow: stride,
            space: config.colorSpace,
            bitmapInfo: config.bitmapInfo,
            provider: dataProvider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        )
    }

    // MARK: - BGR 转换（需要拷贝）

    /// BGR24 格式需要交换通道为 RGB，无法零拷贝
    static func bgrToNSImage(_ handle: HalconImageHandle) -> NSImage? {
        guard handle.format == .bgr24 || handle.format == .bgra32 else {
            return toNSImage(handle)
        }

        guard let dataPtr = handle.dataPointer else { return nil }

        let width = Int(handle.width)
        let height = Int(handle.height)
        let stride = Int(handle.stride)
        let isBGRA = handle.format == .bgra32
        let srcChannels = isBGRA ? 4 : 3
        let dstChannels = 4 // 统一输出 RGBA

        // 分配转换缓冲区
        let dstStride = width * dstChannels
        var rgbaData = [UInt8](repeating: 0, count: dstStride * height)

        // 逐像素交换 B/R 通道
        for y in 0..<height {
            let srcRow = dataPtr.advanced(by: y * stride)
            let dstOffset = y * dstStride
            for x in 0..<width {
                let srcOffset = x * srcChannels
                let dstPixel = dstOffset + x * dstChannels
                rgbaData[dstPixel + 0] = srcRow[srcOffset + 2] // R <- B
                rgbaData[dstPixel + 1] = srcRow[srcOffset + 1] // G
                rgbaData[dstPixel + 2] = srcRow[srcOffset + 0] // B <- R
                rgbaData[dstPixel + 3] = isBGRA ? srcRow[srcOffset + 3] : 255 // A
            }
        }

        // 从转换后的 RGBA 数据创建 CGImage
        guard let dataProvider = CGDataProvider(data: Data(rgbaData) as CFData) else {
            return nil
        }

        guard let cgImage = CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: dstStride,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: dataProvider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        ) else {
            return nil
        }

        return NSImage(
            cgImage: cgImage,
            size: NSSize(width: CGFloat(width), height: CGFloat(height))
        )
    }

    /// 智能转换：自动选择最优路径
    static func convert(_ handle: HalconImageHandle) -> NSImage? {
        switch handle.format {
        case .bgr24, .bgra32:
            // BGR 系列需要通道交换
            return bgrToNSImage(handle)
        default:
            // Mono8, RGB24, RGBA32 可零拷贝
            return toNSImage(handle)
        }
    }

    // MARK: - 内部辅助

    /// CGImage 构建参数
    private struct CGImageConfig {
        let bitsPerComponent: Int
        let bitsPerPixel: Int
        let colorSpace: CGColorSpace
        let bitmapInfo: CGBitmapInfo
    }

    /// 根据像素格式返回 CGImage 配置
    private static func cgImageConfig(for format: PixelFormatType, width: Int, stride: Int) -> CGImageConfig? {
        switch format {
        case .mono8:
            return CGImageConfig(
                bitsPerComponent: 8,
                bitsPerPixel: 8,
                colorSpace: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
            )

        case .mono16:
            return CGImageConfig(
                bitsPerComponent: 16,
                bitsPerPixel: 16,
                colorSpace: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
            )

        case .rgb24:
            return CGImageConfig(
                bitsPerComponent: 8,
                bitsPerPixel: 24,
                colorSpace: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
            )

        case .rgba32:
            return CGImageConfig(
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                colorSpace: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
            )

        case .bgr24, .bgra32:
            // BGR 格式不能直接用 CGImage 表示，需要先转换
            // 调用方应使用 bgrToNSImage 代替
            return nil

        case .float32:
            // 浮点图像需要归一化，暂不支持直接显示
            return nil
        }
    }
}
