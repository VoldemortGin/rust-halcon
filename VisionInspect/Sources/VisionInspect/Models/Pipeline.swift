// Pipeline.swift
// 检测管线数据模型 - 树状结构的处理节点

import Foundation

/// 管线节点类型
enum PipelineNodeType: Sendable, Equatable {
    case cameraInput       // 相机输入
    case triggerConfig     // 触发配置
    case preprocessing     // 预处理
    case thresholdBinary   // 阈值二值化
    case morphologyClose   // 形态学闭运算
    case detection         // 检测（父节点）
    case edgeDetection     // 边缘检测
    case blobAnalysis      // 斑块分析
    case ocrVerification   // OCR 验证
    case output            // 输出
    case gaussianBlur      // 高斯模糊
    case custom(String)    // 自定义节点

    /// 显示名称
    var displayName: String {
        switch self {
        case .cameraInput:     return "Camera Input"
        case .triggerConfig:   return "Trigger Configuration"
        case .preprocessing:   return "Preprocessing"
        case .thresholdBinary: return "Threshold Binary"
        case .morphologyClose: return "Morphology Close"
        case .detection:       return "Detection"
        case .edgeDetection:   return "Edge Detection"
        case .blobAnalysis:    return "Blob Analysis"
        case .ocrVerification: return "OCR Verification"
        case .output:          return "Output"
        case .gaussianBlur:    return "Gaussian Blur"
        case .custom(let name): return name
        }
    }

    /// SF Symbols 图标名
    var iconName: String {
        switch self {
        case .cameraInput:     return "camera"
        case .triggerConfig:   return "bolt"
        case .preprocessing:   return "wand.and.stars"
        case .thresholdBinary: return "slider.horizontal.below.rectangle"
        case .morphologyClose: return "circle.grid.cross"
        case .detection:       return "eye"
        case .edgeDetection:   return "square.dashed"
        case .blobAnalysis:    return "circle.hexagongrid"
        case .ocrVerification: return "textformat.abc"
        case .output:          return "arrow.right.square"
        case .gaussianBlur:    return "drop.halffull"
        case .custom:          return "puzzlepiece"
        }
    }
}

/// 节点执行状态
enum NodeStatus: Sendable {
    case idle     // 空闲
    case running  // 运行中
    case success  // 成功完成
    case error    // 执行出错

    /// 状态颜色标识
    var colorName: String {
        switch self {
        case .idle:    return "secondary"
        case .running: return "blue"
        case .success: return "green"
        case .error:   return "red"
        }
    }
}

/// 管线节点
struct PipelineNode: Identifiable, Sendable {
    let id: UUID
    /// 节点名称
    var name: String
    /// 节点类型
    var nodeType: PipelineNodeType
    /// 子节点列表
    var children: [PipelineNode]
    /// 树展开状态
    var isExpanded: Bool
    /// 执行耗时（毫秒）
    var executionTime: Double?
    /// 执行状态
    var status: NodeStatus
    /// 附加描述信息
    var description: String?

    init(
        id: UUID = UUID(),
        name: String,
        nodeType: PipelineNodeType,
        children: [PipelineNode] = [],
        isExpanded: Bool = true,
        executionTime: Double? = nil,
        status: NodeStatus = .idle,
        description: String? = nil
    ) {
        self.id = id
        self.name = name
        self.nodeType = nodeType
        self.children = children
        self.isExpanded = isExpanded
        self.executionTime = executionTime
        self.status = status
        self.description = description
    }

    /// 格式化耗时字符串
    var executionTimeString: String? {
        guard let time = executionTime else { return nil }
        return String(format: "%.0fms", time)
    }
}

/// 检测管线
struct InspectionPipeline: Sendable {
    /// 管线节点列表（顶层）
    var nodes: [PipelineNode]

    /// 管线总耗时（毫秒）
    var totalExecutionTime: Double {
        nodes.reduce(0) { sum, node in
            sum + (node.executionTime ?? 0) + node.children.reduce(0) { $0 + ($1.executionTime ?? 0) }
        }
    }

    /// 默认管线配置（匹配 Figma 设计）
    static var `default`: InspectionPipeline {
        InspectionPipeline(nodes: [
            // 相机输入 (8ms)
            PipelineNode(
                name: "Camera Input",
                nodeType: .cameraInput,
                children: [
                    PipelineNode(
                        name: "GigE Vision Camera",
                        nodeType: .cameraInput,
                        executionTime: 5,
                        status: .success,
                        description: "GigE Vision 相机"
                    ),
                ],
                executionTime: 8,
                status: .success,
                description: "图像采集"
            ),

            // 触发配置 (3ms)
            PipelineNode(
                name: "Trigger Configuration",
                nodeType: .triggerConfig,
                children: [
                    PipelineNode(
                        name: "External Trigger Mode",
                        nodeType: .triggerConfig,
                        status: .success,
                        description: "外部触发"
                    ),
                    PipelineNode(
                        name: "Exposure: 15ms",
                        nodeType: .triggerConfig,
                        status: .success,
                        description: "曝光时间 15ms"
                    ),
                ],
                executionTime: 3,
                status: .success,
                description: "触发与曝光配置"
            ),

            // 预处理 (24ms)
            PipelineNode(
                name: "Preprocessing",
                nodeType: .preprocessing,
                children: [
                    PipelineNode(
                        name: "Gaussian Blur",
                        nodeType: .gaussianBlur,
                        executionTime: 8,
                        status: .success,
                        description: "σ=1.5, ksize=5"
                    ),
                ],
                executionTime: 24,
                status: .success,
                description: "图像预处理"
            ),

            // 阈值二值化 (12ms)
            PipelineNode(
                name: "Threshold Binary",
                nodeType: .thresholdBinary,
                children: [
                    PipelineNode(
                        name: "Method: Otsu",
                        nodeType: .thresholdBinary,
                        status: .success,
                        description: "Otsu 自适应阈值"
                    ),
                    PipelineNode(
                        name: "Min Value: 128",
                        nodeType: .thresholdBinary,
                        status: .success,
                        description: "最小阈值 128"
                    ),
                ],
                executionTime: 12,
                status: .success,
                description: "二值化处理"
            ),

            // 形态学闭运算 (4ms)
            PipelineNode(
                name: "Morphology Close",
                nodeType: .morphologyClose,
                executionTime: 4,
                status: .success,
                description: "3x3 矩形核"
            ),

            // 检测 (45ms)
            PipelineNode(
                name: "Detection",
                nodeType: .detection,
                children: [
                    PipelineNode(
                        name: "Edge Detection",
                        nodeType: .edgeDetection,
                        executionTime: 15,
                        status: .success,
                        description: "Canny 边缘检测"
                    ),
                    PipelineNode(
                        name: "Blob Analysis",
                        nodeType: .blobAnalysis,
                        executionTime: 18,
                        status: .success,
                        description: "斑块连通域分析"
                    ),
                    PipelineNode(
                        name: "OCR Verification",
                        nodeType: .ocrVerification,
                        executionTime: 12,
                        status: .success,
                        description: "字符识别验证"
                    ),
                ],
                executionTime: 45,
                status: .success,
                description: "多重检测"
            ),

            // 输出
            PipelineNode(
                name: "Output",
                nodeType: .output,
                status: .success,
                description: "结果输出"
            ),
        ])
    }
}
