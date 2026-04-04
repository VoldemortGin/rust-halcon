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

    // MARK: - ROI

    /// 当前绘制的 ROI 列表
    var rois: [ROI] = []

    /// 正在绘制中的 ROI（临时）
    var drawingROI: ROI?

    /// 多边形绘制中的临时点
    var polygonPoints: [CGPoint] = []

    // MARK: - 检测结果

    /// 检测结果列表
    var detectionResults: [DetectionResult] = []

    /// 检测统计信息
    var inspectionStats: InspectionStats = .init()

    /// 最近一次管线执行总耗时（毫秒）
    var lastPipelineExecutionTime: Double = 0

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

    // MARK: - ROI 操作

    /// 完成当前绘制中的 ROI 并添加到列表
    func finalizeDrawingROI() {
        if let roi = drawingROI {
            rois.append(roi)
            drawingROI = nil
        }
    }

    /// 完成多边形 ROI 绘制
    func finalizePolygonROI() {
        guard polygonPoints.count >= 3 else {
            polygonPoints.removeAll()
            return
        }
        let roi = ROI(shape: ROIShape.polygon(points: polygonPoints))
        rois.append(roi)
        polygonPoints.removeAll()
    }

    /// 清除所有 ROI
    func clearROIs() {
        rois.removeAll()
        drawingROI = nil
        polygonPoints.removeAll()
    }

    // MARK: - Pipeline 执行

    /// 执行整个管线
    func executePipeline() {
        guard let image = currentImage else { return }

        let bridge = HalconBridge.shared

        // 标记所有节点为运行中
        setAllNodesStatus(.running)
        isRunning = true
        let startTime = CFAbsoluteTimeGetCurrent()

        // 构建 Pipeline JSON
        let pipelineJson = buildPipelineJson()

        guard let pipelineHandle = bridge.pipelineFromJson(pipelineJson) else {
            setAllNodesStatus(.error)
            isRunning = false
            return
        }

        // 执行 Pipeline
        guard let resultJson = bridge.pipelineExecute(pipelineHandle, input: image) else {
            setAllNodesStatus(.error)
            isRunning = false
            return
        }

        let totalTime = (CFAbsoluteTimeGetCurrent() - startTime) * 1000
        lastPipelineExecutionTime = totalTime

        // 解析结果 JSON
        parsePipelineResults(resultJson, totalTime: totalTime)

        isRunning = false
    }

    /// 构建 Pipeline JSON
    private func buildPipelineJson() -> String {
        var steps: [[String: Any]] = []

        for node in pipeline.nodes {
            switch node.nodeType {
            case .preprocessing, .gaussianBlur:
                steps.append(["type": "gaussian_blur", "ksize": 5, "sigma": 1.5])
            case .thresholdBinary:
                steps.append(["type": "threshold", "low": Int(thresholdSettings.minThreshold), "high": Int(thresholdSettings.maxThreshold)])
            case .morphologyClose:
                steps.append(["type": "closing", "ksize": morphologySettings.kernelSize, "shape": morphologySettings.shape.rawValue])
            case .edgeDetection:
                steps.append(["type": "canny", "threshold1": 50.0, "threshold2": 150.0, "aperture_size": 3])
            case .blobAnalysis:
                steps.append(["type": "find_contours", "mode": 1])
            default:
                break
            }

            // Also include children steps
            for child in node.children {
                switch child.nodeType {
                case .gaussianBlur:
                    steps.append(["type": "gaussian_blur", "ksize": 5, "sigma": 1.5])
                case .thresholdBinary:
                    steps.append(["type": "threshold", "low": Int(thresholdSettings.minThreshold), "high": Int(thresholdSettings.maxThreshold)])
                case .edgeDetection:
                    steps.append(["type": "canny", "threshold1": 50.0, "threshold2": 150.0, "aperture_size": 3])
                case .blobAnalysis:
                    steps.append(["type": "find_contours", "mode": 1])
                default:
                    break
                }
            }
        }

        let dict: [String: Any] = ["steps": steps]
        guard let data = try? JSONSerialization.data(withJSONObject: dict),
              let json = String(data: data, encoding: .utf8) else {
            return "{\"steps\":[]}"
        }
        return json
    }

    /// 解析 Pipeline 执行结果
    private func parsePipelineResults(_ json: String, totalTime: Double) {
        guard let data = json.data(using: .utf8),
              let result = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            setAllNodesStatus(.error)
            return
        }

        // 更新节点状态
        let stepResults = result["steps"] as? [[String: Any]] ?? []
        var nodeIndex = 0
        for i in pipeline.nodes.indices {
            if nodeIndex < stepResults.count {
                let stepResult = stepResults[nodeIndex]
                let success = stepResult["success"] as? Bool ?? true
                let stepTime = stepResult["time_ms"] as? Double ?? 0
                pipeline.nodes[i].status = success ? .success : .error
                pipeline.nodes[i].executionTime = stepTime
                nodeIndex += 1
            } else {
                pipeline.nodes[i].status = .success
                pipeline.nodes[i].executionTime = totalTime / Double(pipeline.nodes.count)
            }
        }

        // 更新检测结果
        let detections = result["detections"] as? [[String: Any]] ?? []
        var newResults: [DetectionResult] = []
        var passCount = 0
        var failCount = 0
        for (idx, det) in detections.enumerated() {
            let passed = det["passed"] as? Bool ?? true
            let x = det["x"] as? Double ?? 0
            let y = det["y"] as? Double ?? 0
            let w = det["width"] as? Double ?? 0
            let h = det["height"] as? Double ?? 0
            let confidence = det["confidence"] as? Double
            let label = passed ? "PASS #\(idx + 1)" : "FAIL #\(idx + 1)"
            newResults.append(DetectionResult(
                label: label, passed: passed,
                boundingRect: CGRect(x: x, y: y, width: w, height: h),
                confidence: confidence
            ))
            if passed { passCount += 1 } else { failCount += 1 }
        }

        detectionResults = newResults
        inspectionStats.passCount += passCount
        inspectionStats.failCount += failCount
        inspectionStats.totalCount += passCount + failCount
        inspectionStats.overallPass = failCount == 0
        frameCount += 1
    }

    /// 设置所有节点的状态
    private func setAllNodesStatus(_ status: NodeStatus) {
        for i in pipeline.nodes.indices {
            pipeline.nodes[i].status = status
            for j in pipeline.nodes[i].children.indices {
                pipeline.nodes[i].children[j].status = status
            }
        }
    }

    // MARK: - 应用参数变更

    /// 将当前参数设置应用到图像
    func applyParameters() {
        guard let image = currentImage else { return }
        let bridge = HalconBridge.shared

        var resultImage: HalconImageHandle? = image

        // 应用阈值
        if let img = resultImage {
            resultImage = bridge.threshold(img,
                                           low: UInt8(clamping: Int(thresholdSettings.minThreshold)),
                                           high: UInt8(clamping: Int(thresholdSettings.maxThreshold)))
        }

        // 应用形态学操作
        if let img = resultImage {
            let ksize = Int32(morphologySettings.kernelSize)
            let iterations = Int32(morphologySettings.iterations)
            switch thresholdSettings.morphologyType {
            case .erode:
                resultImage = bridge.erode(img, ksize: ksize, iterations: iterations)
            case .dilate:
                resultImage = bridge.dilate(img, ksize: ksize, iterations: iterations)
            case .open:
                resultImage = bridge.opening(img, ksize: ksize, shape: morphologySettings.shape)
            case .close:
                resultImage = bridge.closing(img, ksize: ksize, shape: morphologySettings.shape)
            }
        }

        // 更新显示
        if let img = resultImage {
            displayImage = ImageConverter.convert(img)
        }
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
