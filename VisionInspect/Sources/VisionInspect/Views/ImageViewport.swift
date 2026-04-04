// 中央图像视口 — 主图像显示区域，含检测叠加层、ROI 绘制和缩放控件
import SwiftUI

struct ImageViewport: View {
    @Environment(AppState.self) private var state

    private let bgColor = Color(red: 0.078, green: 0.078, blue: 0.086)
    private let textColor = Color(red: 0.898, green: 0.898, blue: 0.906)
    private let dimColor = Color(red: 0.596, green: 0.596, blue: 0.624)
    private let borderColor = Color(red: 0.282, green: 0.282, blue: 0.290)

    // ROI 绘制状态（本地）
    @State private var dragStart: CGPoint?
    @State private var dragCurrent: CGPoint?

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
                let ox = (geo.size.width - nsImage.size.width * scale) / 2
                let oy = (geo.size.height - nsImage.size.height * scale) / 2
                ZStack {
                    Image(nsImage: nsImage)
                        .resizable()
                        .interpolation(.none)
                        .aspectRatio(contentMode: .fit)

                    detectionOverlay(scale: scale, imageSize: nsImage.size, containerSize: geo.size)

                    // ROI 叠加层
                    roiOverlay(scale: scale, ox: ox, oy: oy)

                    // 正在绘制的 ROI
                    drawingROIOverlay(scale: scale, ox: ox, oy: oy)

                    // 多边形绘制中的点和线
                    polygonDrawingOverlay(scale: scale, ox: ox, oy: oy)
                }
                .frame(width: geo.size.width, height: geo.size.height)
                .contentShape(Rectangle())
                .onContinuousHover { phase in
                    if case .active(let pt) = phase {
                        let imgX = (pt.x - ox) / scale
                        let imgY = (pt.y - oy) / scale
                        state.cursorPosition = CGPoint(x: max(0, imgX), y: max(0, imgY))
                    }
                }
                .gesture(roiDragGesture(scale: scale, ox: ox, oy: oy))
                .gesture(roiTapGesture(scale: scale, ox: ox, oy: oy))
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

    // MARK: - ROI 叠加层（已完成的 ROI）
    private func roiOverlay(scale: Double, ox: CGFloat, oy: CGFloat) -> some View {
        ForEach(state.rois) { roi in
            roiShape(roi: roi, scale: scale, ox: ox, oy: oy)
        }
    }

    @ViewBuilder
    private func roiShape(roi: ROI, scale: Double, ox: CGFloat, oy: CGFloat) -> some View {
        switch roi.shape {
        case .rectangle(let x, let y, let width, let height):
            let screenRect = CGRect(
                x: ox + x * scale,
                y: oy + y * scale,
                width: width * scale,
                height: height * scale
            )
            Rectangle()
                .fill(roi.color.opacity(0.15))
                .overlay(Rectangle().stroke(roi.color, lineWidth: roi.isSelected ? 2.5 : 1.5))
                .frame(width: screenRect.width, height: screenRect.height)
                .position(x: screenRect.midX, y: screenRect.midY)

        case .circle(let centerX, let centerY, let radius):
            let screenCX = ox + centerX * scale
            let screenCY = oy + centerY * scale
            let screenR = radius * scale
            Circle()
                .fill(roi.color.opacity(0.15))
                .overlay(Circle().stroke(roi.color, lineWidth: roi.isSelected ? 2.5 : 1.5))
                .frame(width: screenR * 2, height: screenR * 2)
                .position(x: screenCX, y: screenCY)

        case .polygon(let points):
            let screenPoints = points.map { CGPoint(x: ox + $0.x * scale, y: oy + $0.y * scale) }
            if screenPoints.count >= 3 {
                Path { path in
                    path.move(to: screenPoints[0])
                    for pt in screenPoints.dropFirst() { path.addLine(to: pt) }
                    path.closeSubpath()
                }
                .fill(roi.color.opacity(0.15))
                .overlay(
                    Path { path in
                        path.move(to: screenPoints[0])
                        for pt in screenPoints.dropFirst() { path.addLine(to: pt) }
                        path.closeSubpath()
                    }
                    .stroke(roi.color, lineWidth: roi.isSelected ? 2.5 : 1.5)
                )
            }
        }
    }

    // MARK: - 正在绘制的 ROI（拖拽中）
    @ViewBuilder
    private func drawingROIOverlay(scale: Double, ox: CGFloat, oy: CGFloat) -> some View {
        if let start = dragStart, let current = dragCurrent {
            let color = Color.cyan
            switch state.selectedTool {
            case .roiRect:
                let minX = min(start.x, current.x)
                let minY = min(start.y, current.y)
                let w = abs(current.x - start.x)
                let h = abs(current.y - start.y)
                Rectangle()
                    .fill(color.opacity(0.15))
                    .overlay(Rectangle().stroke(color, lineWidth: 1.5).strokeBorder(style: StrokeStyle(lineWidth: 1.5, dash: [6, 3])))
                    .frame(width: w, height: h)
                    .position(x: minX + w / 2, y: minY + h / 2)

            case .roiCircle:
                let dx = current.x - start.x
                let dy = current.y - start.y
                let r = sqrt(dx * dx + dy * dy)
                Circle()
                    .fill(color.opacity(0.15))
                    .overlay(Circle().stroke(color, lineWidth: 1.5))
                    .frame(width: r * 2, height: r * 2)
                    .position(x: start.x, y: start.y)

            default:
                EmptyView()
            }
        }
    }

    // MARK: - 多边形绘制中的点和线
    @ViewBuilder
    private func polygonDrawingOverlay(scale: Double, ox: CGFloat, oy: CGFloat) -> some View {
        if state.selectedTool == .roiPolygon && !state.polygonPoints.isEmpty {
            let color = Color.cyan
            let screenPoints = state.polygonPoints.map {
                CGPoint(x: ox + $0.x * scale, y: oy + $0.y * scale)
            }

            // 绘制已有的线段
            Path { path in
                path.move(to: screenPoints[0])
                for pt in screenPoints.dropFirst() { path.addLine(to: pt) }
            }
            .stroke(color, lineWidth: 1.5)

            // 绘制顶点
            ForEach(0..<screenPoints.count, id: \.self) { i in
                Circle()
                    .fill(color)
                    .frame(width: 8, height: 8)
                    .position(screenPoints[i])
            }
        }
    }

    // MARK: - ROI 手势

    private func roiDragGesture(scale: Double, ox: CGFloat, oy: CGFloat) -> some Gesture {
        DragGesture(minimumDistance: 2)
            .onChanged { value in
                guard state.selectedTool == .roiRect || state.selectedTool == .roiCircle else { return }
                if dragStart == nil {
                    dragStart = value.startLocation
                }
                dragCurrent = value.location
            }
            .onEnded { value in
                guard state.selectedTool == .roiRect || state.selectedTool == .roiCircle else { return }
                guard let start = dragStart else { return }
                let end = value.location

                // 将屏幕坐标转为图像坐标
                let imgStartX = (start.x - ox) / scale
                let imgStartY = (start.y - oy) / scale
                let imgEndX = (end.x - ox) / scale
                let imgEndY = (end.y - oy) / scale

                switch state.selectedTool {
                case .roiRect:
                    let x = min(imgStartX, imgEndX)
                    let y = min(imgStartY, imgEndY)
                    let w = abs(imgEndX - imgStartX)
                    let h = abs(imgEndY - imgStartY)
                    if w > 2 && h > 2 {
                        let roi = ROI(shape: .rectangle(x: x, y: y, width: w, height: h))
                        state.rois.append(roi)
                    }

                case .roiCircle:
                    let dx = imgEndX - imgStartX
                    let dy = imgEndY - imgStartY
                    let r = sqrt(dx * dx + dy * dy)
                    if r > 2 {
                        let roi = ROI(shape: .circle(centerX: imgStartX, centerY: imgStartY, radius: r))
                        state.rois.append(roi)
                    }

                default: break
                }

                dragStart = nil
                dragCurrent = nil
            }
    }

    private func roiTapGesture(scale: Double, ox: CGFloat, oy: CGFloat) -> some Gesture {
        // Single click for polygon point, simulate double-click with timer
        TapGesture(count: 2)
            .onEnded {
                guard state.selectedTool == .roiPolygon else { return }
                state.finalizePolygonROI()
            }
            .exclusively(before:
                TapGesture(count: 1)
                    .onEnded {
                        guard state.selectedTool == .roiPolygon else { return }
                        let imgX = (state.cursorPosition.x)
                        let imgY = (state.cursorPosition.y)
                        state.polygonPoints.append(CGPoint(x: imgX, y: imgY))
                    }
            )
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
                if !state.rois.isEmpty {
                    roiInfoBar
                }
            }
            .padding(.horizontal, 12).padding(.bottom, 8)
        }
    }

    @ViewBuilder
    private var frameInfoBar: some View {
        if let info = state.frameInfo {
            HStack(spacing: 8) {
                Text("Frame #\(info.frameNumber)")
                Text("|"); Text("\(info.width)x\(info.height)")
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

    private var roiInfoBar: some View {
        HStack(spacing: 8) {
            Image(systemName: "rectangle.dashed")
                .font(.system(size: 10))
            Text("ROIs: \(state.rois.count)")
            if state.selectedTool == .roiPolygon && !state.polygonPoints.isEmpty {
                Text("|")
                Text("Points: \(state.polygonPoints.count)")
            }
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
