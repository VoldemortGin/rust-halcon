// 左侧 Pipeline 侧边栏 — 对应 Figma 设计中的 PipelineSidebar
import SwiftUI

struct PipelineSidebar: View {
    @Environment(AppState.self) private var state

    private let bgColor = Color(red: 0.137, green: 0.137, blue: 0.145)
    private let borderColor = Color(red: 0.282, green: 0.282, blue: 0.290)
    private let textColor = Color(red: 0.898, green: 0.898, blue: 0.906)
    private let dimColor = Color(red: 0.596, green: 0.596, blue: 0.624)

    var body: some View {
        VStack(spacing: 0) {
            // 标题栏
            HStack {
                Text("Inspection Pipeline")
                    .font(.system(size: 11.375, weight: .semibold))
                    .foregroundStyle(textColor)
                Spacer()
                Button(action: {}) {
                    Image(systemName: "plus")
                        .font(.system(size: 12))
                        .foregroundStyle(dimColor)
                        .frame(width: 19.5, height: 19.5)
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 9.75)
            .frame(height: 39)

            borderColor.frame(height: 1)

            // 节点树
            ScrollView {
                LazyVStack(spacing: 0) {
                    ForEach(state.pipeline.nodes) { node in
                        PipelineNodeRow(node: node, depth: 0)
                    }
                }
            }

            Spacer()

            // Run All 按钮
            Button(action: { state.executePipeline() }) {
                HStack(spacing: 6) {
                    Image(systemName: "play.fill").font(.system(size: 11))
                    Text("Run All").font(.system(size: 12, weight: .medium))
                }
                .foregroundStyle(.white)
                .frame(maxWidth: .infinity)
                .frame(height: 32)
                .background(
                    LinearGradient(
                        colors: [Color(red: 0.188, green: 0.820, blue: 0.345),
                                 Color(red: 0.157, green: 0.700, blue: 0.300)],
                        startPoint: .top, endPoint: .bottom
                    )
                )
                .cornerRadius(6)
            }
            .buttonStyle(.plain)
            .padding(.horizontal, 8)
            .padding(.vertical, 8)
        }
        .background(bgColor)
    }
}

// MARK: - 节点行
struct PipelineNodeRow: View {
    let node: PipelineNode
    let depth: Int
    @Environment(AppState.self) private var state

    private let textColor = Color(red: 0.898, green: 0.898, blue: 0.906)
    private let dimColor = Color(red: 0.596, green: 0.596, blue: 0.624)
    private let selectedBg = Color(red: 0.039, green: 0.518, blue: 1.0).opacity(0.2)
    private let badgeBg = Color(red: 0.227, green: 0.227, blue: 0.235)

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 6.5) {
                if depth > 0 {
                    Color.clear.frame(width: CGFloat(depth) * 16)
                }

                // 展开箭头
                if !node.children.isEmpty {
                    Button(action: { state.toggleNodeExpansion(node.id) }) {
                        Image(systemName: node.isExpanded ? "chevron.down" : "chevron.right")
                            .font(.system(size: 8, weight: .semibold))
                            .foregroundStyle(dimColor)
                            .frame(width: 11.375, height: 11.375)
                    }
                    .buttonStyle(.plain)
                } else {
                    Color.clear.frame(width: 11.375)
                }

                // 状态灯
                Circle()
                    .fill(statusColor)
                    .frame(width: 6.5, height: 6.5)

                // 名称
                Text(node.name)
                    .font(.system(size: 11.375, weight: node.children.isEmpty ? .regular : .semibold))
                    .foregroundStyle(textColor)
                    .lineLimit(1)

                Spacer()

                // 耗时
                if let time = node.executionTime {
                    Text("\(Int(time))ms")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(dimColor)
                        .padding(.horizontal, 4.5)
                        .padding(.vertical, 1.5)
                        .background(badgeBg)
                        .cornerRadius(3.25)
                }
            }
            .padding(.leading, 8)
            .padding(.trailing, 6.5)
            .frame(height: 26)
            .background(state.selectedNodeId == node.id ? selectedBg : Color.clear)
            .contentShape(Rectangle())
            .onTapGesture { state.selectedNodeId = node.id }

            // 子节点
            if node.isExpanded {
                ForEach(node.children) { child in
                    PipelineNodeRow(node: child, depth: depth + 1)
                }
            }
        }
    }

    private var statusColor: Color {
        switch node.status {
        case .idle: return dimColor
        case .running: return .yellow
        case .success: return Color(red: 0.188, green: 0.820, blue: 0.345)
        case .error: return .red
        }
    }
}
