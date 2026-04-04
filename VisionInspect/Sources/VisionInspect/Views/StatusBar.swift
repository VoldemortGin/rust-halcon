// 底部状态栏 — 相机状态、检测统计、系统资源
import SwiftUI

struct StatusBar: View {
    @Environment(AppState.self) private var state

    private let bgColor = Color(red: 0.137, green: 0.137, blue: 0.145)
    private let borderColor = Color(red: 0.282, green: 0.282, blue: 0.290)
    private let textColor = Color(red: 0.898, green: 0.898, blue: 0.906)
    private let dimColor = Color(red: 0.596, green: 0.596, blue: 0.624)
    private let greenColor = Color(red: 0.188, green: 0.820, blue: 0.345)

    var body: some View {
        HStack(spacing: 0) {
            // 左侧：连接状态 + Pipeline 执行时间
            HStack(spacing: 12) {
                HStack(spacing: 4) {
                    Circle().fill(state.isConnected ? greenColor : .red).frame(width: 6, height: 6)
                    Text(state.isConnected ? "Camera: Connected" : "Camera: Disconnected")
                }
                Text(String(format: "%.1f FPS", state.cameraFPS)).foregroundStyle(textColor)
                Text("Frame: \(state.frameCount)")
                if state.lastPipelineExecutionTime > 0 {
                    Text("|").foregroundStyle(dimColor)
                    Text(String(format: "Pipeline: %.1fms", state.lastPipelineExecutionTime))
                        .foregroundStyle(textColor)
                }
            }

            Spacer()

            // 中间：检测统计
            HStack(spacing: 12) {
                HStack(spacing: 4) {
                    Image(systemName: state.inspectionStats.overallPass ? "checkmark.circle.fill" : "xmark.circle.fill")
                        .foregroundStyle(state.inspectionStats.overallPass ? greenColor : .red)
                    Text(state.inspectionStats.overallPass ? "PASS" : "FAIL")
                        .fontWeight(.bold)
                        .foregroundStyle(state.inspectionStats.overallPass ? greenColor : .red)
                }
                Text("Pass: \(state.inspectionStats.passCount) | Fail: \(state.inspectionStats.failCount) | Total: \(state.inspectionStats.totalCount)")
                if state.inspectionStats.totalCount > 0 {
                    Text("(\(state.inspectionStats.passRateString))")
                        .foregroundStyle(state.inspectionStats.passRate >= 0.9 ? greenColor : .red)
                }
            }

            Spacer()

            // 右侧：ROI 数量 + 系统
            HStack(spacing: 12) {
                if !state.rois.isEmpty {
                    Text("ROIs: \(state.rois.count)").foregroundStyle(textColor)
                }
                Text("CPU: \(Int(state.cpuUsage))%")
                Text("GPU: \(Int(state.gpuUsage))%")
                Text("RAM: \(state.ramUsage)")
                Text(currentTime)
                Text("Project: \(state.projectName)")
            }
        }
        .font(.system(size: 10, design: .monospaced))
        .foregroundStyle(dimColor)
        .padding(.horizontal, 12)
        .frame(height: 24)
        .background(bgColor)
        .overlay(alignment: .top) { borderColor.frame(height: 1) }
    }

    private var currentTime: String {
        let f = DateFormatter(); f.dateFormat = "HH:mm:ss"; return f.string(from: Date())
    }
}
