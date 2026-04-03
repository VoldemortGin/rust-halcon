// 中央图像视口 — 主图像显示区域，含检测叠加层和缩放控件
import SwiftUI

struct ImageViewport: View {
    @Environment(AppState.self) private var state

    private let bgColor = Color(red: 0.078, green: 0.078, blue: 0.086)
    private let textColor = Color(red: 0.898, green: 0.898, blue: 0.906)
    private let dimColor = Color(red: 0.596, green: 0.596, blue: 0.624)
    private let borderColor = Color(red: 0.282, green: 0.282, blue: 0.290)

    var body: some View {
        ZStack {
            bgColor.ignoresSafeArea()
            imageContent
            overlayControls
        }
    }

    // MARK: - 图像
    @ViewBuilder
    private var imageContent: some View {
        if let nsImage = state.displayImage {
            GeometryReader { geo in
                let scale = fitScale(imageSize: nsImage.size, containerSize: geo.size)
                ZStack {
                    Image(nsImage: nsImage)
                        .resizable()
                        .interpolation(.none)
                        .aspectRatio(contentMode: .fit)

                    detectionOverlay(scale: scale, imageSize: nsImage.size, containerSize: geo.size)
                }
                .frame(width: geo.size.width, height: geo.size.height)
                .onContinuousHover { phase in
                    if case .active(let pt) = phase {
                        let imgX = (pt.x - (geo.size.width - nsImage.size.width * scale) / 2) / scale
                        let imgY = (pt.y - (geo.size.height - nsImage.size.height * scale) / 2) / scale
                        state.cursorPosition = CGPoint(x: max(0, imgX), y: max(0, imgY))
                    }
                }
            }
        } else {
            VStack(spacing: 12) {
                Image(systemName: "photo.badge.plus")
                    .font(.system(size: 48)).foregroundStyle(dimColor)
                Text("Open an image or connect a camera")
                    .font(.system(size: 14)).foregroundStyle(dimColor)
            }
        }
    }

    // MARK: - 检测叠加层
    private func detectionOverlay(scale: Double, imageSize: CGSize, containerSize: CGSize) -> some View {
        let ox = (containerSize.width - imageSize.width * scale) / 2
        let oy = (containerSize.height - imageSize.height * scale) / 2

        return ForEach(state.detectionResults) { r in
            let rect = CGRect(
                x: ox + r.boundingRect.origin.x * scale,
                y: oy + r.boundingRect.origin.y * scale,
                width: r.boundingRect.width * scale,
                height: r.boundingRect.height * scale
            )
            ZStack(alignment: .topLeading) {
                Rectangle()
                    .stroke(r.passed ? Color.green : Color.red, lineWidth: 2)
                    .frame(width: rect.width, height: rect.height)
                Text(r.label)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 6).padding(.vertical, 2)
                    .background(r.passed ? Color.green : Color.red)
                    .cornerRadius(3)
                    .offset(y: -22)
            }
            .position(x: rect.midX, y: rect.midY)
        }
    }

    // MARK: - 叠加控件
    private var overlayControls: some View {
        VStack {
            HStack {
                frameInfoBar
                Spacer()
                zoomControls
            }
            .padding(.horizontal, 12).padding(.top, 8)
            Spacer()
            HStack {
                coordinateBar
                Spacer()
            }
            .padding(.horizontal, 12).padding(.bottom, 8)
        }
    }

    @ViewBuilder
    private var frameInfoBar: some View {
        if let info = state.frameInfo {
            HStack(spacing: 8) {
                Text("Frame #\(info.frameNumber)")
                Text("|"); Text("\(info.width)×\(info.height)")
                Text("|"); Text(info.bitDepth)
                Text("|"); Text(String(format: "%.1f FPS", info.fps))
            }
            .font(.system(size: 11, design: .monospaced))
            .foregroundStyle(textColor)
            .padding(.horizontal, 10).padding(.vertical, 5)
            .background(.black.opacity(0.6)).cornerRadius(4)
        }
    }

    private var zoomControls: some View {
        HStack(spacing: 4) {
            Button(action: { state.zoomLevel = max(state.zoomLevel / 1.25, 0.1); state.zoomMode = .custom }) {
                Image(systemName: "minus.magnifyingglass").font(.system(size: 12))
                    .foregroundStyle(textColor).frame(width: 28, height: 28)
            }.buttonStyle(.plain)

            Text("\(Int(state.zoomLevel * 100))%")
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(textColor).frame(width: 44)

            Button(action: { state.zoomLevel = min(state.zoomLevel * 1.25, 10); state.zoomMode = .custom }) {
                Image(systemName: "plus.magnifyingglass").font(.system(size: 12))
                    .foregroundStyle(textColor).frame(width: 28, height: 28)
            }.buttonStyle(.plain)

            Rectangle().fill(borderColor).frame(width: 1, height: 16)

            Button(action: { state.zoomMode = .fit }) {
                Text("Fit").font(.system(size: 11, weight: .medium))
                    .foregroundStyle(state.zoomMode == .fit ? .white : textColor)
                    .padding(.horizontal, 8).padding(.vertical, 4)
                    .background(state.zoomMode == .fit ? Color.accentColor.opacity(0.3) : Color.clear)
                    .cornerRadius(4)
            }.buttonStyle(.plain)

            Button(action: { state.zoomMode = .oneToOne; state.zoomLevel = 1.0 }) {
                Text("1:1").font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(state.zoomMode == .oneToOne ? .white : textColor)
                    .padding(.horizontal, 8).padding(.vertical, 4)
                    .background(state.zoomMode == .oneToOne ? Color.accentColor.opacity(0.3) : Color.clear)
                    .cornerRadius(4)
            }.buttonStyle(.plain)
        }
        .padding(.horizontal, 8).padding(.vertical, 4)
        .background(.black.opacity(0.6)).cornerRadius(6)
    }

    private var coordinateBar: some View {
        HStack(spacing: 8) {
            Text("X: \(Int(state.cursorPosition.x))")
            Text("Y: \(Int(state.cursorPosition.y))")
            Text("|")
            Text("Zoom: \(Int(state.zoomLevel * 100))%")
        }
        .font(.system(size: 11, design: .monospaced))
        .foregroundStyle(textColor)
        .padding(.horizontal, 10).padding(.vertical, 5)
        .background(.black.opacity(0.6)).cornerRadius(4)
    }

    private func fitScale(imageSize: CGSize, containerSize: CGSize) -> Double {
        guard imageSize.width > 0 && imageSize.height > 0 else { return 1.0 }
        return min(containerSize.width / imageSize.width, containerSize.height / imageSize.height)
    }
}
