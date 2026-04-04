// 右侧参数面板 — Parameters / Variables / Results 三个 Tab
import SwiftUI

struct ParametersPanel: View {
    @Environment(AppState.self) private var state

    private let bgColor = Color(red: 0.137, green: 0.137, blue: 0.145)
    private let borderColor = Color(red: 0.282, green: 0.282, blue: 0.290)
    private let dimColor = Color(red: 0.596, green: 0.596, blue: 0.624)
    private let accentBlue = Color(red: 0.039, green: 0.518, blue: 1.0)
    private let textColor = Color(red: 0.898, green: 0.898, blue: 0.906)

    var body: some View {
        @Bindable var state = state
        VStack(spacing: 0) {
            tabBar
            borderColor.frame(height: 1)

            ScrollView {
                VStack(spacing: 0) {
                    switch state.selectedTab {
                    case .parameters: parametersContent
                    case .variables: variablesContent
                    case .results: resultsContent
                    }
                }
                .padding(.vertical, 8)
            }

            Spacer()
            bottomButtons
        }
        .background(bgColor)
    }

    // MARK: - Tab 栏
    private var tabBar: some View {
        HStack(spacing: 0) {
            ForEach(ParameterTab.allCases, id: \.self) { tab in
                Button(action: { state.selectedTab = tab }) {
                    Text(tab.rawValue)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(state.selectedTab == tab ? accentBlue : dimColor)
                        .frame(maxWidth: .infinity).frame(height: 36)
                        .overlay(alignment: .bottom) {
                            if state.selectedTab == tab { accentBlue.frame(height: 2) }
                        }
                }.buttonStyle(.plain)
            }
        }
    }

    // MARK: - Parameters
    private var parametersContent: some View {
        @Bindable var state = state
        return VStack(spacing: 16) {
            SectionHeader(title: "THRESHOLD SETTINGS")
            ParamRow(label: "Min Threshold") {
                NumField(value: $state.thresholdSettings.minThreshold, range: 0...255)
            }
            ParamRow(label: "Max Threshold") {
                SliderVal(value: $state.thresholdSettings.maxThreshold, range: 0...255)
            }
            ParamRow(label: "Morphology") {
                SegControl(selection: $state.thresholdSettings.morphologyType, options: MorphologyType.allCases)
            }

            Divider().padding(.horizontal, 12)

            SectionHeader(title: "DETECTION SETTINGS")
            ParamRow(label: "Min Area (px²)") {
                NumField(value: $state.detectionSettings.minArea, range: 0...100000)
            }
            ParamRow(label: "Sensitivity") {
                SliderVal(value: $state.detectionSettings.sensitivity, range: 0...1, fmt: "%.2f")
            }
            ParamRow(label: "Sub-pixel Accuracy") {
                Toggle("", isOn: $state.detectionSettings.subPixelAccuracy)
                    .toggleStyle(.switch).scaleEffect(0.7)
            }
            ParamRow(label: "GPU Acceleration") {
                Toggle("", isOn: $state.detectionSettings.gpuAcceleration)
                    .toggleStyle(.switch).scaleEffect(0.7)
            }
        }
    }

    // MARK: - Variables
    private var variablesContent: some View {
        VStack(spacing: 8) {
            SectionHeader(title: "PIPELINE VARIABLES")
            VarRow(name: "frame_count", value: "\(state.frameCount)", type: "Int")
            VarRow(name: "camera_fps", value: String(format: "%.1f", state.cameraFPS), type: "Float")
            VarRow(name: "is_connected", value: "\(state.isConnected)", type: "Bool")
        }
    }

    // MARK: - Results
    private var resultsContent: some View {
        VStack(spacing: 8) {
            SectionHeader(title: "INSPECTION RESULTS")
            if state.detectionResults.isEmpty {
                Text("No results yet").font(.system(size: 12)).foregroundStyle(dimColor).padding(.top, 20)
            } else {
                ForEach(state.detectionResults) { r in
                    HStack {
                        Circle().fill(r.passed ? Color.green : Color.red).frame(width: 8, height: 8)
                        Text(r.label).font(.system(size: 11)).foregroundStyle(textColor)
                        Spacer()
                    }.padding(.horizontal, 12)
                }
            }
        }
    }

    // MARK: - 底部按钮
    private var bottomButtons: some View {
        HStack(spacing: 8) {
            Button(action: { state.applyParameters() }) {
                Text("Apply Changes").font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.white).frame(maxWidth: .infinity).frame(height: 28)
                    .background(accentBlue).cornerRadius(5)
            }.buttonStyle(.plain)
            Button(action: { state.thresholdSettings = ThresholdSettings(); state.detectionSettings = DetectionSettings() }) {
                Text("Reset").font(.system(size: 11, weight: .medium))
                    .foregroundStyle(textColor).frame(width: 60).frame(height: 28)
                    .background(Color(red: 0.227, green: 0.227, blue: 0.235)).cornerRadius(5)
                    .overlay(RoundedRectangle(cornerRadius: 5).stroke(borderColor, lineWidth: 1))
            }.buttonStyle(.plain)
        }
        .padding(.horizontal, 12).padding(.vertical, 8)
    }
}

// MARK: - 通用子视图
struct SectionHeader: View {
    let title: String
    var body: some View {
        HStack { Text(title).font(.system(size: 10, weight: .semibold))
            .foregroundStyle(Color(red: 0.596, green: 0.596, blue: 0.624)).tracking(0.5); Spacer() }
            .padding(.horizontal, 12).padding(.top, 4)
    }
}

struct ParamRow<Content: View>: View {
    let label: String; @ViewBuilder let content: Content
    var body: some View {
        HStack { Text(label).font(.system(size: 11))
            .foregroundStyle(Color(red: 0.898, green: 0.898, blue: 0.906)); Spacer(); content }
            .padding(.horizontal, 12)
    }
}

struct NumField: View {
    @Binding var value: Double; let range: ClosedRange<Double>
    var body: some View {
        TextField("", value: $value, format: .number).textFieldStyle(.plain)
            .font(.system(size: 11, design: .monospaced))
            .foregroundStyle(Color(red: 0.898, green: 0.898, blue: 0.906))
            .multilineTextAlignment(.trailing).frame(width: 60)
            .padding(.horizontal, 6).padding(.vertical, 3)
            .background(Color(red: 0.110, green: 0.110, blue: 0.118)).cornerRadius(4)
            .overlay(RoundedRectangle(cornerRadius: 4).stroke(Color(red: 0.282, green: 0.282, blue: 0.290), lineWidth: 1))
    }
}

struct SliderVal: View {
    @Binding var value: Double; let range: ClosedRange<Double>; var fmt: String = "%.0f"
    var body: some View {
        HStack(spacing: 6) {
            Slider(value: $value, in: range).frame(width: 80).tint(Color(red: 0.039, green: 0.518, blue: 1.0))
            Text(String(format: fmt, value)).font(.system(size: 11, design: .monospaced))
                .foregroundStyle(Color(red: 0.898, green: 0.898, blue: 0.906)).frame(width: 36, alignment: .trailing)
        }
    }
}

struct SegControl<T: RawRepresentable & CaseIterable & Hashable>: View where T.RawValue == String {
    @Binding var selection: T; let options: [T]
    var body: some View {
        HStack(spacing: 0) {
            ForEach(options, id: \.self) { opt in
                Button(action: { selection = opt }) {
                    Text(opt.rawValue).font(.system(size: 10, weight: .medium))
                        .foregroundStyle(selection == opt ? .white : Color(red: 0.898, green: 0.898, blue: 0.906))
                        .padding(.horizontal, 8).padding(.vertical, 4)
                        .background(selection == opt ? Color(red: 0.039, green: 0.518, blue: 1.0) : Color.clear)
                }.buttonStyle(.plain)
            }
        }
        .background(Color(red: 0.173, green: 0.173, blue: 0.180)).cornerRadius(4)
        .overlay(RoundedRectangle(cornerRadius: 4).stroke(Color(red: 0.282, green: 0.282, blue: 0.290), lineWidth: 1))
    }
}

struct VarRow: View {
    let name: String; let value: String; let type: String
    var body: some View {
        HStack {
            Text(name).font(.system(size: 11, design: .monospaced)).foregroundStyle(Color(red: 0.898, green: 0.898, blue: 0.906))
            Spacer()
            Text(value).font(.system(size: 11, design: .monospaced)).foregroundStyle(Color(red: 0.596, green: 0.596, blue: 0.624))
            Text(type).font(.system(size: 9, design: .monospaced)).foregroundStyle(Color(red: 0.596, green: 0.596, blue: 0.624))
                .padding(.horizontal, 4).padding(.vertical, 1)
                .background(Color(red: 0.227, green: 0.227, blue: 0.235)).cornerRadius(2)
        }.padding(.horizontal, 12)
    }
}
