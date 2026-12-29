import AppKit
import SwiftUI
import UniformTypeIdentifiers

@MainActor
final class Workbench: ObservableObject {
    let engine: Engine
    @Published var info: Inspection?
    @Published var settings = Settings()
    @Published var source: URL?
    @Published var report: URL?
    @Published var folder: URL?
    @Published var busy = false
    @Published var progress = 0.0
    @Published var status = "就绪"
    @Published var error: String?
    @Published var preview = false
    @Published var inspectorVisible = true
    private var transient: URL?

    init(resources: URL) {
        engine = Engine(resources:resources)
    }

    func clearPreview() {
        if let temp = transient {
            try? FileManager.default.removeItem(at: temp)
            transient = nil
        }
    }

    func load(_ file: URL) async {
        guard !busy else { return }
        busy = true
        progress = 0
        error = nil
        status = "正在检查网格与时间索引"
        defer { busy = false }
        let demo = file.standardizedFileURL == engine.demo.standardizedFileURL
        if demo {
            report = engine.exampleReport
            folder = nil
            preview = false
        }
        do {
            let data = try await engine.inspect(file)
            clearPreview()
            source = file
            info = data
            settings = Settings(data,demo:demo)
            folder = nil
            preview = !demo && data.frames > 1
            if demo {
                status = "示例报告 · 可调整参数重新计算"
            } else {
                report = nil
                status = "正在生成首帧预览"
                let root = FileManager.default.temporaryDirectory.appendingPathComponent("EONPreview-" + UUID().uuidString)
                try FileManager.default.createDirectory(at:root,withIntermediateDirectories:false)
                transient = root
                let target = root.appendingPathComponent("preview")
                var args = ["analyze",data.suggestions.source,"-o",target.path,"--end",String(data.first_s),
                            "--name",settings.name + (preview ? " · 首帧预览" : " · 单帧预览"),"--progress"]
                if !settings.density.isEmpty { args += ["--density",settings.density] }
                if !settings.viscosity.isEmpty { args += ["--viscosity",settings.viscosity] }
                _ = try await engine.execute(args) { [weak self] value,_ in self?.progress = value }
                report = target.appendingPathComponent("report.html")
                status = "临时预览 · 运行分析后保存完整结果"
            }
        } catch is CancellationError {
            status = "预览已取消"
        } catch {
            status = "无法生成预览"
            self.error = error.localizedDescription
        }
    }

    func choose() {
        guard !busy else { return }
        let panel = NSOpenPanel()
        panel.title = "选择 EON 流体场或已有输出的算例"
        panel.allowedContentTypes = ["pvd","pvtu","vtu","xdmf","eoncase","json"].compactMap { UTType(filenameExtension:$0) }
        panel.prompt = "载入"
        if panel.runModal() == .OK, let url = panel.url {
            Task { await load(url) }
        }
    }

    func chooseMap(wall: Bool) {
        let panel = NSOpenPanel()
        panel.title = wall ? "选择全部壁面编号文件" : "选择 V/S 截面映射"
        panel.allowsMultipleSelection = wall
        if wall { panel.allowedContentTypes = [.commaSeparatedText] }
        panel.directoryURL = source?.deletingLastPathComponent()
        if panel.runModal() == .OK, let url = panel.url {
            if wall {
                settings.faces = panel.urls.map(\.path)
                settings.wall = true
            } else {
                settings.map = url.path
                settings.vascular = true
            }
        }
    }

    func launch() {
        guard !busy,let data = info else { return }
        let panel = NSOpenPanel()
        panel.title = "选择结果保存位置"
        panel.message = "将在所选位置新建独立结果目录。"
        panel.prompt = "运行分析"
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        if let folder { panel.directoryURL = folder.deletingLastPathComponent() }
        guard panel.runModal() == .OK,let parent = panel.url else { return }
        let date = DateFormatter()
        date.locale = Locale(identifier:"en_US_POSIX")
        date.dateFormat = "yyyyMMdd-HHmmss"
        let stem = URL(fileURLWithPath:data.file).deletingPathExtension().lastPathComponent
        let target = parent.appendingPathComponent("EONPost-\(stem)-\(date.string(from:Date()))",isDirectory:true)
        Task { await run(to:target) }
    }

    func run(to target: URL) async {
        guard !busy,let data = info else { return }
        busy = true
        error = nil
        status = "准备分析"
        progress = 0
        defer { busy = false }
        do {
            let args = try settings.arguments(data,output:target)
            _ = try await engine.execute(args) { [weak self] value,text in
                self?.progress = value
                self?.status = text
            }
            let finished = target.appendingPathComponent("report.html")
            guard FileManager.default.fileExists(atPath:finished.path) else {
                throw Problem("缺少结果报告。")
            }
            clearPreview()
            report = finished
            folder = target
            preview = false
            status = "分析完成 · 已保存到新目录"
        } catch is CancellationError {
            status = "已取消 · 保留原视图"
        } catch {
            status = "未完成 · 请检查参数"
            self.error = error.localizedDescription
        }
    }
}

@MainActor
struct Inspector: View {
    @ObservedObject var model: Workbench
    @Binding var settings: Settings
    @Environment(\.colorScheme) private var colorScheme
    private let accent = Color(red:0,green:0.42,blue:0.39)
    private var headingColor: Color {
        colorScheme == .dark ? Color(red:0.33,green:0.87,blue:0.76) : accent
    }

    private func row(_ title: String,_ value:Binding<String>,_ unit:String,_ hint:String = "未指定") -> some View {
        HStack(spacing:7) {
            Text(title)
            Spacer()
            TextField(hint,text:value).multilineTextAlignment(.trailing)
                .textFieldStyle(.roundedBorder).frame(width:91)
                .accessibilityLabel(title)
            Text(unit).font(.caption).foregroundStyle(.secondary).frame(width:40,alignment:.leading)
        }
    }

    private func section<Content:View>(_ heading:String,icon:String,@ViewBuilder _ content:()->Content) -> some View {
        VStack(alignment:.leading,spacing:10) {
            Label(heading,systemImage:icon).font(.system(size:13,weight:.semibold)).foregroundStyle(headingColor)
            content()
        }.padding(.vertical,14)
    }

    var body: some View {
        VStack(spacing:0) {
            HStack(spacing:8) {
                Button(action:model.choose) {
                    Label("选择流场",systemImage:"folder").frame(maxWidth:.infinity)
                }.controlSize(.large)
                Button { Task { await model.load(model.engine.demo) } } label:{
                    Label("样例",systemImage:"waveform.path.ecg").frame(minWidth:55)
                }.controlSize(.large)
            }.padding(14).disabled(model.busy)
            Divider()
            ScrollView {
                VStack(alignment:.leading,spacing:0) {
                    if let d = model.info {
                        section("流体数据",icon:"cube") {
                            Text(d.file).font(.headline).lineLimit(2).textSelection(.enabled)
                                .help(d.suggestions.source)
                            Text("\(d.mesh.ale ? "ALE 动网格" : "固定网格")  ·  \(d.frames) 帧")
                            Text("\(d.mesh.active_nodes) 个节点  ·  \(d.mesh.cells) 个体单元")
                                .foregroundStyle(.secondary).monospacedDigit()
                            Text(String(format:"%.6g – %.6g s",d.first_s,d.last_s)).foregroundStyle(.secondary)
                            if let file = d.suggestions.config {
                                Label(file,systemImage:"doc.text").font(.caption).foregroundStyle(.secondary)
                            }
                            ForEach(d.suggestions.messages,id:\.self) { line in
                                Text(line).font(.caption).foregroundStyle(.orange).fixedSize(horizontal:false,vertical:true)
                            }
                        }
                        Divider()
                        section("物性与时间",icon:"clock") {
                            row("密度",$settings.density,"kg/m³")
                            row("动力黏度",$settings.viscosity,"Pa·s")
                            if d.frames > 1 {
                                row("起始时间",$settings.start,"s","首帧")
                                row("截止时间",$settings.end,"s","末帧")
                                row("脉动周期",$settings.period,"s","不分相位")
                                row("强度参考速度",$settings.baselineSpeed,"m/s","局部均值")
                            }
                        }
                        if d.frames > 1 {
                            Divider()
                            section("波动与模态",icon:"waveform.path") {
                                Stepper(value:$settings.modes,in:0...100) {
                                    HStack {
                                        Text("保留 POD 阶数")
                                        Spacer()
                                        Text(settings.modes==0 ? "关闭" : "\(settings.modes)").monospacedDigit()
                                    }
                                }
                                Group {
                                    if settings.hasPeriod {
                                        Picker("中心化",selection:$settings.phase) {
                                            Text("时间均值").tag(false)
                                            Text("相位均值").tag(true)
                                        }.pickerStyle(.segmented)
                                    }
                                    if settings.modes > 0 && d.frames >= 3 {
                                        Toggle("POD 留出检验",isOn:$settings.holdout)
                                        if settings.holdout {
                                            if settings.hasPeriod {
                                                Stepper("留出末尾 \(settings.holdoutCycles) 拍",value:$settings.holdoutCycles,in:1...max(1,d.frames/2-1))
                                            } else {
                                                Stepper("留出末尾 \(settings.holdoutFrames) 帧",value:$settings.holdoutFrames,in:1...max(1,d.frames-2))
                                            }
                                            Text(settings.hasPeriod && settings.phase ? "前段至少需要两拍。用后段实测速度检验投影误差。" : "前段另建基底，保留全时窗 POD 结果。")
                                                .font(.caption).foregroundStyle(.secondary)
                                        }
                                    }
                                    Toggle(settings.modes > 0 ? "SPOD 与系数频谱" : "独立 SPOD",isOn:$settings.spectrum)
                                    if settings.spectrum {
                                        row("分段长度",$settings.segment,"帧","必填")
                                        row("导出频率",$settings.frequency,"Hz","主峰")
                                    }
                                }
                                Toggle("动态模态分解 DMD",isOn:$settings.dmd)
                                if settings.dmd {
                                    Stepper("DMD 秩上限   \(settings.dmdRank)",value:$settings.dmdRank,in:1...200)
                                    Stepper("连续帧数   \(settings.delays)",value:$settings.delays,in:1...max(1,d.frames-2))
                                    Picker("DMD 基准",selection:$settings.dmdCenter) {
                                        Text("原始速度").tag("raw")
                                        Text("去时间均值").tag("time")
                                        Text("去相位均值").tag("phase")
                                    }
                                }
                                if d.mesh.tet {
                                    Toggle("参考域生产与耗散",isOn:$settings.budget)
                                    if settings.budget && (settings.viscosity.isEmpty || settings.density.isEmpty) {
                                        Text("填写正的密度和动力黏度后可输出耗散率。")
                                            .font(.caption).foregroundStyle(.secondary)
                                    }
                                }
                                DisclosureGroup("积分方式") {
                                    VStack(alignment:.leading,spacing:8) {
                                        Toggle("各快照等权",isOn:$settings.uniform)
                                        Toggle("集总质量矩阵",isOn:$settings.lumped)
                                    }.padding(.top,5)
                                }
                            }
                        }
                        Divider()
                        DisclosureGroup("固定空间探针") {
                            VStack(alignment:.leading,spacing:8) {
                                Text("每行一个 X Y Z 坐标，单位为米。域外读数留空。")
                                    .font(.caption).foregroundStyle(.secondary)
                                TextField("例如 0 0 0.033",text:$settings.probeText,axis:.vertical)
                                    .textFieldStyle(.roundedBorder).lineLimit(1...5)
                                if d.frames > 1 && !settings.probeText.isEmpty {
                                    row("Welch 窗长",$settings.probeWindow,"帧","不计算频谱")
                                }
                            }.padding(.top,5)
                        }
                        if d.mesh.tet && d.mesh.node_identity == "mesh_node_id" {
                            Divider()
                            section("血管分析",icon:"point.3.connected.trianglepath.dotted") {
                                HStack {
                                    Toggle("区域与截面",isOn:$settings.vascular)
                                    Spacer()
                                    Button(settings.map.isEmpty ? "选择映射…" : "更换映射…") {
                                        model.chooseMap(wall:false)
                                    }.help(settings.map)
                                }
                                if d.frames > 1 {
                                    HStack {
                                        Toggle("壁面剪切",isOn:$settings.wall)
                                        Spacer()
                                        Button(settings.faces.isEmpty ? "选择面文件…" : "\(settings.faces.count) 个文件…") {
                                            model.chooseMap(wall:true)
                                        }.help(settings.faces.joined(separator:"\n"))
                                    }
                                    if settings.wall { row("积分起点",$settings.wallStart,"s","首帧") }
                                }
                            }
                        }
                        Divider()
                        section("结果文件",icon:"square.and.arrow.down") {
                            TextField("报告标题",text:$settings.name).textFieldStyle(.roundedBorder)
                            Toggle("读回原始快照复核",isOn:$settings.verify)
                                .help("将再次读取输入并核对导出量。复核通过后保存，详细误差见报告的计算说明。")
                            Toggle("EONStudio 静态视图",isOn:$settings.studio)
                            if d.frames > 1 {
                                Toggle("逐帧瞬时场",isOn:$settings.series)
                                if settings.hasPeriod { Toggle("逐相位统计场",isOn:$settings.phaseFields) }
                                if settings.modes > 0 { Toggle("POD 重构序列",isOn:$settings.reconstruction) }
                            }
                        }
                    }
                }.frame(maxWidth:.infinity,alignment:.leading).padding(.horizontal,17)
            }.disabled(model.busy)
            Divider()
            VStack(spacing:10) {
                if model.busy {
                    ProgressView(value:model.progress,total:1).controlSize(.small)
                }
                HStack {
                    Text(model.status).font(.caption).foregroundStyle(.secondary).lineLimit(2)
                    Spacer()
                    if model.busy { Text("\(Int(100*model.progress))%").font(.caption).monospacedDigit() }
                }
                if model.busy {
                    Button { model.engine.cancel() } label: { Text("取消").frame(maxWidth:.infinity) }
                        .controlSize(.large)
                } else {
                    Button(action:model.launch) {
                        Label("运行分析…",systemImage:"play.fill").frame(maxWidth:.infinity)
                    }.buttonStyle(.borderedProminent).controlSize(.large).disabled(model.info == nil)
                }
            }.padding(14)
        }.font(.system(size:13)).frame(width:294).background(Color(nsColor:.controlBackgroundColor))
            .tint(accent)
    }
}
