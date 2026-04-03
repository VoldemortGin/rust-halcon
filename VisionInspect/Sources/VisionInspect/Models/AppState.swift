// AppState.swift
// 全局应用状态 - 使用 @Observable 宏（macOS 14+ / Swift 5.9+）

import AppKit
import Foundation
import Observation

/// 全局应用状态，驱动 UI 更新
@Observable
final class AppState {

    // MARK: - 管线状态

    /// 当前检测管线配置
    var pipeline: InspectionPipeline = .default

    /// 选中的管线节点 ID
    var selectedNodeId: UUID?

    // MARK: - 图像状态

    /// 当前加载的 Halcon 图像句柄
    var currentImage: HalconImageHandle?

    /// 用于 SwiftUI 显示的 NSImage
    var displayImage: NSImage?

    /// 当前帧信息
    var frameInfo: FrameInfo?

    // MARK: - 视口控制

    /// 当前缩放级别
    var zoomLevel: Double = 1.0

    /// 缩放模式
    var zoomMode: ZoomMode = .fit

    /// 光标在图像上的位置
    var cursorPosition: CGPoint = .zero

    /// 当前选中的视口工具
    var selectedTool: ViewportTool = .select

    // MARK: - 检测结果

    /// 检测结果列表
    var detectionResults: [DetectionResult] = []

    /// 检测统计信息
    var inspectionStats: InspectionStats = .init()

    // MARK: - 连接与运行状态

    /// 是否已连接相机/数据源
    var isConnected: Bool = false

    /// 检测是否正在运行
    var isRunning: Bool = false

    /// 是否暂停
    var isPaused: Bool = false

    /// 相机帧率
    var cameraFPS: Double = 0

    /// 已处理帧数
    var frameCount: Int = 0

    // MARK: - 系统监控

    /// CPU 使用率 (0~100)
    var cpuUsage: Double = 0

    /// GPU 使用率 (0~100)
    var gpuUsage: Double = 0

    /// 内存使用量描述
    var ramUsage: String = "0 MB"

    /// 项目名称
    var projectName: String = "Untitled"

    // MARK: - 右侧面板

    /// 当前选中的参数面板选项卡
    var selectedTab: ParameterTab = .parameters

    // MARK: - 参数设置（对应选中节点）

    /// 阈值设置
    var thresholdSettings: ThresholdSettings = .init()

    /// 检测设置
    var detectionSettings: DetectionSettings = .init()

    /// 形态学设置
    var morphologySettings: MorphologySettings = .init()

    // MARK: - 计算属性

    /// 管线总耗时描述
    var pipelineTimeString: String {
        let totalMs = pipeline.totalExecutionTime
        return String(format: "%.0fms", totalMs)
    }

    /// 缩放百分比字符串
    var zoomPercentageString: String {
        String(format: "%.0f%%", zoomLevel * 100)
    }

    /// 光标位置字符串
    var cursorPositionString: String {
        String(format: "(%.0f, %.0f)", cursorPosition.x, cursorPosition.y)
    }

    // MARK: - 操作方法

    /// 加载图像文件
    /// - Parameter path: 文件路径
    /// - Returns: 是否成功
    @discardableResult
    func loadImage(from path: String) -> Bool {
        let bridge = HalconBridge.shared
        guard let handle = bridge.readImage(path: path) else {
            return false
        }

        currentImage = handle
        displayImage = ImageConverter.convert(handle)
        frameInfo = FrameInfo(
            frameNumber: frameCount,
            width: Int(handle.width),
            height: Int(handle.height),
            bitDepth: formatDescription(handle.format),
            fps: cameraFPS
        )
        frameCount += 1
        return true
    }

    /// 重置检测统计
    func resetStats() {
        inspectionStats = .init()
        detectionResults = []
        frameCount = 0
    }

    /// 切换运行/暂停状态
    func toggleRunning() {
        if isRunning {
            isPaused.toggle()
        } else {
            isRunning = true
            isPaused = false
        }
    }

    /// 停止运行
    func stop() {
        isRunning = false
        isPaused = false
    }

    // MARK: - 管线操作

    /// 切换节点展开/折叠状态
    func toggleNodeExpansion(_ nodeId: UUID) {
        toggleNodeInList(&pipeline.nodes, nodeId: nodeId)
    }

    private func toggleNodeInList(_ nodes: inout [PipelineNode], nodeId: UUID) {
        for i in nodes.indices {
            if nodes[i].id == nodeId {
                nodes[i].isExpanded.toggle()
                return
            }
            toggleNodeInList(&nodes[i].children, nodeId: nodeId)
        }
    }

    // MARK: - 辅助方法

    /// 像素格式描述
    private func formatDescription(_ format: PixelFormatType) -> String {
        switch format {
        case .mono8:   return "Mono 8bit"
        case .mono16:  return "Mono 16bit"
        case .float32: return "Float 32bit"
        case .rgb24:   return "RGB 24bit"
        case .bgr24:   return "BGR 24bit"
        case .rgba32:  return "RGBA 32bit"
        case .bgra32:  return "BGRA 32bit"
        }
    }
}
