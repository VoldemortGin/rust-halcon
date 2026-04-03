// swift-tools-version: 5.10
// VisionInspect - Rust Halcon 机器视觉检测前端

import PackageDescription
import Foundation

// 动态获取项目根目录（VisionInspect 的父目录）
let packageDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent().path
let projectRoot = URL(fileURLWithPath: packageDir).deletingLastPathComponent().path

let package = Package(
    name: "VisionInspect",
    platforms: [
        .macOS(.v14),
    ],
    targets: [
        // C FFI 桥接层：封装 Rust 生成的 C 头文件
        .systemLibrary(
            name: "CHalconFFI",
            path: "Sources/CHalconFFI",
            pkgConfig: nil,
            providers: []
        ),
        // 主可执行目标
        .executableTarget(
            name: "VisionInspect",
            dependencies: ["CHalconFFI"],
            path: "Sources/VisionInspect",
            linkerSettings: [
                .unsafeFlags([
                    "-L\(projectRoot)/target/release",
                    "-L\(projectRoot)/target/debug",
                ]),
                .linkedLibrary("halcon_ffi"),
            ]
        ),
    ]
)
