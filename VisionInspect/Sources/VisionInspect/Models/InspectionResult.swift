// InspectionResult.swift
// 检测结果数据模型

import Foundation
import SwiftUI

/// 单项检测结果
struct DetectionResult: Identifiable, Sendable {
    let id: UUID
    /// 标签文字，如 "PASS #1"、"FAIL: Scratch"
    var label: String
    /// 是否通过
    var passed: Bool
    /// 检测区域包围矩形
    var boundingRect: CGRect
    /// 置信度（0.0~1.0）
    var confidence: Double?

    init(
        id: UUID = UUID(),
        label: String,
        passed: Bool,
        boundingRect: CGRect,
        confidence: Double? = nil
    ) {
        self.id = id
        self.label = label
        self.passed = passed
        self.boundingRect = boundingRect
        self.confidence = confidence
    }
}

/// 检测统计信息
struct InspectionStats: Sendable {
    /// 通过数量
    var passCount: Int = 0
    /// 失败数量
    var failCount: Int = 0
    /// 总检测数量
    var totalCount: Int = 0
    /// 整体是否通过
    var overallPass: Bool = true

    /// 通过率
    var passRate: Double {
        guard totalCount > 0 else { return 0 }
        return Double(passCount) / Double(totalCount)
    }

    /// 格式化通过率字符串
    var passRateString: String {
        String(format: "%.1f%%", passRate * 100)
    }
}

/// 帧信息
struct FrameInfo: Sendable {
    /// 帧编号
    var frameNumber: Int
    /// 图像宽度
    var width: Int
    /// 图像高度
    var height: Int
    /// 位深度描述，如 "Mono 8bit"
    var bitDepth: String
    /// 当前帧率
    var fps: Double

    /// 分辨率描述字符串
    var resolutionString: String {
        "\(width) x \(height)"
    }
}

/// 视口交互工具
enum ViewportTool: String, CaseIterable, Sendable {
    case select     = "Select"
    case roiRect    = "ROI Rect"
    case roiCircle  = "ROI Circle"
    case roiPolygon = "ROI Polygon"
    case measure    = "Measure"
    case zoom       = "Zoom"

    /// SF Symbols 图标名
    var iconName: String {
        switch self {
        case .select:     return "cursorarrow"
        case .roiRect:    return "rectangle.dashed"
        case .roiCircle:  return "circle.dashed"
        case .roiPolygon: return "pentagon"
        case .measure:    return "ruler"
        case .zoom:       return "magnifyingglass"
        }
    }
}

/// 缩放模式
enum ZoomMode: Sendable {
    case fit       // 适应窗口
    case oneToOne  // 1:1 像素
    case custom    // 自定义缩放
}

/// 右侧面板选项卡
enum ParameterTab: String, CaseIterable, Sendable {
    case parameters = "Parameters"
    case variables  = "Variables"
    case results    = "Results"

    /// 显示标题
    var title: String { rawValue }

    /// SF Symbols 图标名
    var iconName: String {
        switch self {
        case .parameters: return "slider.horizontal.3"
        case .variables:  return "function"
        case .results:    return "checkmark.circle"
        }
    }
}

/// ROI 形状类型
enum ROIShape {
    case rectangle(x: CGFloat, y: CGFloat, width: CGFloat, height: CGFloat)
    case circle(centerX: CGFloat, centerY: CGFloat, radius: CGFloat)
    case polygon(points: [CGPoint])
}

/// 感兴趣区域
struct ROI: Identifiable {
    let id = UUID()
    var shape: ROIShape
    var color: Color = .cyan
    var isSelected: Bool = false
}

/// 阈值参数设置
struct ThresholdSettings: Sendable {
    /// 最小阈值
    var minThreshold: Double = 128
    /// 最大阈值
    var maxThreshold: Double = 255
    /// 形态学类型
    var morphologyType: MorphologyType = .erode
}

/// 形态学操作类型
enum MorphologyType: String, CaseIterable, Sendable {
    case erode  = "Erode"
    case dilate = "Dilate"
    case open   = "Open"
    case close  = "Close"

    /// 中文描述
    var localizedName: String {
        switch self {
        case .erode:  return "腐蚀"
        case .dilate: return "膨胀"
        case .open:   return "开运算"
        case .close:  return "闭运算"
        }
    }
}

/// 检测参数设置
struct DetectionSettings: Sendable {
    /// 最小面积过滤
    var minArea: Double = 500
    /// 检测灵敏度
    var sensitivity: Double = 0.85
    /// 亚像素精度
    var subPixelAccuracy: Bool = true
    /// GPU 加速
    var gpuAcceleration: Bool = true
}

/// 形态学参数设置
struct MorphologySettings: Sendable {
    /// 核大小（正奇数）
    var kernelSize: Int = 3
    /// 核形状
    var shape: KernelShapeType = .rect
    /// 迭代次数
    var iterations: Int = 1
}
