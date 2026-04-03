// 主窗口布局 — 按 Figma 设计稿实现三栏布局
import SwiftUI

struct MainWindow: View {
    @Environment(AppState.self) private var state

    var body: some View {
        VStack(spacing: 0) {
            // 顶部自定义工具栏
            ToolbarView()

            // 主内容区域：左侧边栏 + 中央视口 + 右侧参数面板
            HStack(spacing: 0) {
                PipelineSidebar()
                    .frame(width: 239)

                Divider()

                // 中央区域：视口 + 底部工具栏
                VStack(spacing: 0) {
                    ImageViewport()
                    BottomToolbar()
                }

                Divider()

                ParametersPanel()
                    .frame(width: 240)
            }

            // 底部状态栏
            StatusBar()
        }
        .background(Color(red: 0.11, green: 0.11, blue: 0.118))
        .preferredColorScheme(.dark)
    }
}

#Preview {
    MainWindow()
        .environment(AppState())
        .frame(width: 1920, height: 1080)
}
