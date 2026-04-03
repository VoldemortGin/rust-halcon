// 底部工具栏 — 工具选择区域
import SwiftUI

struct BottomToolbar: View {
    @Environment(AppState.self) private var state

    private let bgColor = Color(red: 0.137, green: 0.137, blue: 0.145)
    private let borderColor = Color(red: 0.282, green: 0.282, blue: 0.290)
    private let selectedBg = Color(red: 0.039, green: 0.518, blue: 1.0)
    private let textColor = Color(red: 0.898, green: 0.898, blue: 0.906)

    var body: some View {
        HStack(spacing: 0) {
            Spacer()
            HStack(spacing: 2) {
                ForEach(ViewportTool.allCases, id: \.self) { tool in
                    Button(action: { state.selectedTool = tool }) {
                        VStack(spacing: 2) {
                            Image(systemName: tool.iconName)
                                .font(.system(size: 13))
                                .foregroundStyle(state.selectedTool == tool ? .white : textColor)
                            Text(tool.rawValue)
                                .font(.system(size: 8.5, weight: .medium))
                                .foregroundStyle(state.selectedTool == tool ? .white : textColor)
                        }
                        .frame(width: 56, height: 38)
                        .background(state.selectedTool == tool ? selectedBg : Color.clear)
                        .cornerRadius(6)
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 4).padding(.vertical, 4)
            .background(Color(red: 0.173, green: 0.173, blue: 0.180))
            .cornerRadius(8)
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(borderColor, lineWidth: 1))
            Spacer()
        }
        .frame(height: 52)
        .background(bgColor)
        .overlay(alignment: .top) { borderColor.frame(height: 1) }
    }
}
