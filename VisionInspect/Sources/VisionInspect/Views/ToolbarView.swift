// 顶部工具栏 — 对应 Figma 设计中的 RefinedToolbar
import SwiftUI

struct ToolbarView: View {
    @Environment(AppState.self) private var state

    private let toolbarBg = Color(red: 0.173, green: 0.173, blue: 0.180)
    private let borderColor = Color(red: 0.282, green: 0.282, blue: 0.290)
    private let textColor = Color(red: 0.898, green: 0.898, blue: 0.906)
    private let accentBlue = Color(red: 0.039, green: 0.518, blue: 1.0)

    var body: some View {
        HStack(spacing: 0) {
            leftSection
            separator
            controlButtons
            separator
            fileButtons
            Spacer()
            rightSection
        }
        .frame(height: 52)
        .background(toolbarBg)
        .overlay(alignment: .bottom) {
            borderColor.frame(height: 1)
        }
    }

    // MARK: - 左侧：应用图标和标题
    private var leftSection: some View {
        HStack(spacing: 6.5) {
            Color.clear.frame(width: 60)
            Image(systemName: "eye.trianglebadge.exclamationmark")
                .font(.system(size: 14))
                .foregroundStyle(accentBlue)
            Text("VisionInspect")
                .font(.system(size: 11.375, weight: .semibold))
                .foregroundStyle(textColor)
        }
        .padding(.horizontal, 6.5)
    }

    // MARK: - 控制按钮：Connect / Run / Stop / Pause
    private var controlButtons: some View {
        HStack(spacing: 6.5) {
            ToolbarIconButton(icon: "cable.connector", label: "Connect",
                              isActive: state.isConnected, activeColor: .green) {
                state.isConnected.toggle()
            }
            ToolbarIconButton(icon: "play.fill", label: "Run",
                              isActive: state.isRunning, activeColor: .green) {
                state.isRunning = true; state.isPaused = false
            }
            ToolbarIconButton(icon: "stop.fill", label: "Stop") {
                state.isRunning = false; state.isPaused = false
            }
            ToolbarIconButton(icon: "pause.fill", label: "Pause") {
                state.isPaused.toggle()
            }
        }
        .padding(.horizontal, 6.5)
    }

    // MARK: - 文件按钮：Open / Save / Export
    private var fileButtons: some View {
        HStack(spacing: 6.5) {
            ToolbarIconButton(icon: "folder", label: "Open") { openFile() }
            ToolbarIconButton(icon: "square.and.arrow.down", label: "Save") { saveFile() }
            ToolbarIconButton(icon: "square.and.arrow.up", label: "Export") { saveFile() }
        }
        .padding(.horizontal, 6.5)
    }

    // MARK: - 右侧：搜索框 + 设置 + 头像
    private var rightSection: some View {
        HStack(spacing: 8) {
            SearchField()
            Button(action: {}) {
                Image(systemName: "gearshape")
                    .font(.system(size: 13))
                    .foregroundStyle(textColor)
                    .frame(width: 22.75, height: 22.75)
            }
            .buttonStyle(.plain)

            ZStack {
                LinearGradient(
                    colors: [accentBlue, Color(red: 0.369, green: 0.361, blue: 0.902)],
                    startPoint: .topLeading, endPoint: .bottomTrailing
                )
                Text("JD")
                    .font(.system(size: 9.75, weight: .semibold))
                    .foregroundStyle(.white)
            }
            .frame(width: 22.75, height: 22.75)
            .clipShape(Circle())
        }
        .padding(.trailing, 12)
    }

    private var separator: some View {
        Rectangle().fill(borderColor).frame(width: 1, height: 26)
    }

    private func openFile() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.png, .jpeg, .tiff, .bmp]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            state.loadImage(from: url.path)
        }
    }

    private func saveFile() {
        guard let image = state.currentImage else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        if panel.runModal() == .OK, let url = panel.url {
            _ = HalconBridge.shared.writeImage(image, path: url.path)
        }
    }
}

// MARK: - 工具栏图标按钮
struct ToolbarIconButton: View {
    let icon: String
    let label: String
    var isActive: Bool = false
    var activeColor: Color = .blue
    var action: () -> Void

    private let textColor = Color(red: 0.898, green: 0.898, blue: 0.906)

    var body: some View {
        Button(action: action) {
            VStack(spacing: 1.625) {
                Image(systemName: icon)
                    .font(.system(size: 12))
                    .foregroundStyle(isActive ? activeColor : textColor)
                    .frame(height: 13)
                Text(label)
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(textColor)
            }
            .frame(width: 56, height: 31.125)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .cornerRadius(6)
    }
}

// MARK: - 搜索框
struct SearchField: View {
    private let bgColor = Color(red: 0.110, green: 0.110, blue: 0.118)
    private let borderColor = Color(red: 0.282, green: 0.282, blue: 0.290)
    private let dimColor = Color(red: 0.596, green: 0.596, blue: 0.624)
    private let kbdBg = Color(red: 0.227, green: 0.227, blue: 0.235)

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 11))
                .foregroundStyle(dimColor)
            Text("Search...")
                .font(.system(size: 11.375))
                .foregroundStyle(dimColor)
            Spacer()
            Text("⌘K")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(dimColor)
                .padding(.horizontal, 5)
                .padding(.vertical, 2)
                .background(kbdBg)
                .cornerRadius(3.25)
                .overlay(RoundedRectangle(cornerRadius: 3.25).stroke(borderColor, lineWidth: 1))
        }
        .padding(.horizontal, 10)
        .frame(width: 200, height: 26)
        .background(bgColor)
        .cornerRadius(6)
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(borderColor, lineWidth: 1))
    }
}
