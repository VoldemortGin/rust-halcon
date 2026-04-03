// VisionInspectApp.swift
// 应用入口 - 机器视觉检测工具主窗口

import SwiftUI

@main
struct VisionInspectApp: App {
    // 全局应用状态
    @State private var appState = AppState()

    var body: some Scene {
        WindowGroup {
            MainWindow()
                .environment(appState)
                .frame(
                    minWidth: 1280, idealWidth: 1920, maxWidth: .infinity,
                    minHeight: 720, idealHeight: 1080, maxHeight: .infinity
                )
                .preferredColorScheme(.dark)
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1920, height: 1080)
    }
}
