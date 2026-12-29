import Foundation

struct Inspection: Decodable {
    struct Mesh: Decodable {
        let active_nodes: Int
        let cells: Int
        let ale: Bool
        let pressure: Bool
        let cells_by_vtk_type: [String: Int]
        let node_identity: String
        var tet: Bool { Set(cells_by_vtk_type.keys) == ["10"] }
    }
    struct Hints: Decodable {
        let source: String
        let config: String?
        let density: Double?
        let viscosity: Double?
        let period: Double?
        let spod: Int?
        let vascular_map: String?
        let wall_faces: [String]
        let wall_start: Double?
        let messages: [String]
    }
    let file: String
    let frames: Int
    let first_s: Double
    let last_s: Double
    let mesh: Mesh
    let suggestions: Hints
}

struct Problem: LocalizedError {
    let description: String
    init(_ description: String) { self.description = description }
    var errorDescription: String? { description }
}

struct Settings {
    var density = "", viscosity = "", period = "", wallStart = ""
    var start = "", end = "", segment = "", frequency = "", baselineSpeed = ""
    var modes = 6
    var holdout = false, holdoutCycles = 1, holdoutFrames = 1
    var hasPeriod: Bool { !period.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    var dmd = false, dmdRank = 12, delays = 1, dmdCenter = "raw"
    var phase = false, budget = false, phaseFields = false, reconstruction = false
    var studio = true, series = false, uniform = false, lumped = false, verify = false
    var vascular = false, wall = false, spectrum = false
    var map = "", faces: [String] = []
    var probeText = "", probeWindow = ""
    var name = ""

    init() {}
    init(_ data: Inspection, demo: Bool) {
        let h = data.suggestions
        func number(_ v: Double?) -> String {
            v.map { String(format: "%.12g", $0) } ?? ""
        }
        name = demo ? "脉动弯管 · 合成验证" : URL(fileURLWithPath: data.file).deletingPathExtension().lastPathComponent
        density = number(h.density)
        viscosity = number(h.viscosity)
        period = number(h.period)
        segment = h.spod.map(String.init) ?? ""
        spectrum = h.spod != nil
        dmd = demo
        verify = demo
        holdout = demo
        if demo {
            probeText = "0 0 0.033\n0.003 0 0.032"
            probeWindow = segment
        }
        delays = demo ? 4 : 1
        wallStart = number(h.wall_start)
        map = h.vascular_map ?? ""
        faces = h.wall_faces
        vascular = !map.isEmpty
        wall = !faces.isEmpty && !viscosity.isEmpty
        budget = data.mesh.tet && data.frames > 1
        phaseFields = demo
    }

    func arguments(_ data: Inspection, output: URL) throws -> [String] {
        var args = ["analyze",data.suggestions.source,"-o",output.path,"--progress"]
        if !name.isEmpty { args += ["--name",name] }
        func value(_ text: String, _ flag: String, _ label: String,
                   positive: Bool = true, integral: Bool = false) throws {
            let raw = text.trimmingCharacters(in:.whitespacesAndNewlines)
            guard !raw.isEmpty else { return }
            guard let x = Double(raw), x.isFinite, positive ? x > 0 : x >= 0,
                  !integral || Int(raw) != nil else { throw Problem("请检查\(label)的数值。") }
            args += ["--" + flag,raw]
        }
        try value(density,"density","密度")
        try value(viscosity,"viscosity","动力黏度")
        if studio { args.append("--studio") }
        if vascular {
            guard !map.isEmpty else { throw Problem("请选择截面映射。") }
            args += ["--vascular-map", map]
        }
        if verify { args.append("--verify") }
        let points = probeText.split(omittingEmptySubsequences: false, whereSeparator: { $0.isNewline })
        for (i,line) in points.enumerated() {
            if line.allSatisfy({ $0.isWhitespace }) { continue }
            let fields = line.split(whereSeparator: { $0.isWhitespace || $0 == "," || $0 == "，" }).map(String.init)
            guard fields.count == 3,fields.allSatisfy({ Double($0)?.isFinite == true }) else {
                throw Problem("探针第 \(i+1) 行需要三个有限坐标，单位为米。")
            }
            args.append("--probe")
            args.append(contentsOf: fields)
        }
        guard data.frames > 1 else { return args }
        if !probeText.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty {
            try value(probeWindow,"probe-welch","探针分段帧数",integral:true)
        }
        try value(start,"start","起始时间",positive:false)
        try value(end,"end","截止时间",positive:false)
        try value(period,"period","周期")
        try value(baselineSpeed,"reference-speed","参考速度")
        args += ["--modes",String(modes)]
        if holdout && modes > 0 {
            if hasPeriod {
                args += ["--pod-holdout-cycles",String(holdoutCycles)]
            } else {
                args += ["--pod-holdout-frames",String(holdoutFrames)]
            }
        }
        if uniform { args += ["--weighting","uniform"] }
        if lumped { args.append("--lumped") }
        if series { args.append("--series") }
        if dmd {
            if dmdCenter == "phase" && !hasPeriod { throw Problem("相位中心化 DMD 需要指定周期。") }
            args += ["--dmd",String(dmdRank),"--dmd-delays",String(delays),"--dmd-center",dmdCenter]
        }
        if budget { args.append("--budget") }
        if hasPeriod {
            if phase && (modes > 0 || spectrum) { args += ["--center","phase"] }
            if phaseFields { args.append("--phase-fields") }
        }
        if modes > 0 && reconstruction { args.append("--reconstruct") }
        if spectrum {
            guard let size = Int(segment), size >= 4 else { throw Problem("SPOD 每段至少需要 4 帧。") }
            try value(segment,"spod","SPOD 分段帧数",integral:true)
            try value(frequency,"frequency","频率",positive:false)
        }
        if wall {
            guard !faces.isEmpty && !viscosity.isEmpty else { throw Problem("壁面剪切需要动力黏度和面编号文件。") }
            args += ["--wall-faces"] + faces
            try value(wallStart,"wall-start","壁面起点",positive:false)
        }
        return args
    }
}

@MainActor
final class Engine {
    let resources: URL
    init(resources: URL) { self.resources = resources }
    var demo: URL { resources.appendingPathComponent("Demo/input/case.json") }
    var exampleReport: URL { resources.appendingPathComponent("Demo/report.html") }
    private var job: Process?
    private var cancelled = false

    func cancel() {
        guard let job,job.isRunning else { return }
        cancelled = true
        job.interrupt()
    }

    func execute(_ args: [String], progress: @escaping @MainActor @Sendable (Double,String) -> Void) async throws -> Data {
        guard job == nil else { throw Problem("上一项分析仍在运行。") }
        cancelled = false
        let proc = Process()
        let bundled = resources.appendingPathComponent("Runtime/bin/python3")
        let manager = FileManager.default
        if manager.isExecutableFile(atPath:bundled.path) {
            proc.executableURL = bundled
        } else {
            let pointer = resources.appendingPathComponent("python.path")
            let path = try String(contentsOf:pointer,encoding:.utf8).trimmingCharacters(in:.newlines)
            guard manager.isExecutableFile(atPath:path) else { throw Problem("找不到构建时选用的 Python 环境，请重新构建应用。") }
            proc.executableURL = URL(fileURLWithPath:path)
        }
        // Always import the copy packaged inside this application. Neither the
        // current directory nor a case directory participates in Python lookup.
        let boot = """
        import sys, signal
        sys.path.insert(0, sys.argv.pop(1))
        signal.signal(signal.SIGINT, signal.default_int_handler)
        from eonpost.cli import main
        try:
            sys.exit(main())
        except KeyboardInterrupt:
            sys.exit(130)
        """
        proc.arguments = ["-I","-B","-c",boot,resources.appendingPathComponent("Core").path] + args
        let cache = manager.temporaryDirectory.appendingPathComponent("EONPost-\(UUID().uuidString)",isDirectory:true)
        try manager.createDirectory(at:cache, withIntermediateDirectories:true)
        defer { try? manager.removeItem(at:cache) }
        proc.currentDirectoryURL = cache
        proc.environment = ["PATH":"/usr/bin:/bin","LANG":"en_US.UTF-8",
                            "HOME":manager.homeDirectoryForCurrentUser.path,
                            "TMPDIR":cache.path,"MPLCONFIGDIR":cache.path,"XDG_CACHE_HOME":cache.path,
                            "PYVISTA_OFF_SCREEN":"true"]
        let out = Pipe(), err = Pipe()
        proc.standardOutput = out
        proc.standardError = err
        proc.standardInput = FileHandle.nullDevice
        try proc.run()
        job = proc
        defer { job = nil }
        let stdout = Task.detached(priority:.userInitiated) {
            out.fileHandleForReading.readDataToEndOfFile()
        }
        let logs = Task.detached(priority:.userInitiated) { () -> String in
            var tail = ""
            do {
                for try await line in err.fileHandleForReading.bytes.lines {
                    let parts = line.split(separator:" ",maxSplits:1)
                    if parts.count == 2,let value = Double(parts[0]), (0...1).contains(value) {
                        await progress(value,String(parts[1]))
                    } else {
                        tail = String((tail + "\n" + line).suffix(1800))
                    }
                }
            } catch {
                tail = error.localizedDescription
            }
            return tail.trimmingCharacters(in:.whitespacesAndNewlines)
        }
        let exit = await Task.detached(priority:.userInitiated) {
            proc.waitUntilExit()
            return proc.terminationStatus
        }.value
        let response = await stdout.value
        let message = await logs.value
        if exit == 130 || (cancelled && exit != 0) { throw CancellationError() }
        guard exit == 0 else {
            throw Problem(message.isEmpty ? "分析程序退出，状态码 \(exit)。" : message)
        }
        return response
    }

    func inspect(_ file: URL) async throws -> Inspection {
        let bytes = try await execute(["inspect",file.path,"--suggest"]) { _,_ in }
        return try JSONDecoder().decode(Inspection.self,from:bytes)
    }
}
