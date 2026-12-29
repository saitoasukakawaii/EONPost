// Exercise the real SwiftUI controls and Python process without using the desktop.
import SwiftUI
import WebKit

@main
@MainActor
struct MacCheck {
    static func main() {
        let app = NSApplication.shared
        app.setActivationPolicy(.prohibited)
        Task {
            do {
                try await verify()
                print("Native analysis, loading, cancellation, embedded report and exports passed")
                exit(0)
            } catch { print("FAILED",error.localizedDescription);exit(2) }
        }
        DispatchQueue.main.asyncAfter(deadline:.now()+180) { print("Test timed out");exit(5) }
        app.run()
    }

    static func verify() async throws {
        let args = CommandLine.arguments
        let resources = URL(fileURLWithPath:args[1],isDirectory:true)
        let target = URL(fileURLWithPath:args[2],isDirectory:true)
        let fm = FileManager.default
        try fm.createDirectory(at:target,withIntermediateDirectories:false)
        let model = Workbench(resources:resources)
        defer { model.clearPreview() }
        let controller = ReportController()
        controller.failure = { message in print(message); model.error = message }
        controller.saveDestination = { name in
            print("Writing",name)
            return target.appendingPathComponent(name)
        }
        let rect = NSRect(x:0,y:0,width:1470,height:1080)
        let window = NSWindow(contentRect:rect,styleMask:[.borderless],backing:.buffered,defer:false)
        let host = NSHostingView(rootView:WorkspaceView(model:model,controller:controller))
        host.sizingOptions = [.minSize]
        host.frame = rect
        window.contentView = host
        defer { withExtendedLifetime(window) {} }
        let web = controller.web

        func ready(_ url:URL?) async throws {
            for _ in 0..<220 {
                if let error = model.error { throw Problem(error) }
                if let url,controller.current?.path == url.path,web.url?.path == url.path,!web.isLoading,
                   let ok = try? await web.evaluateJavaScript("document.body?.dataset.ready === 'true' && document.body.scrollWidth<=innerWidth+2") as? Bool,
                   ok { return }
                try await Task.sleep(for:.milliseconds(55))
            }
            let detail = try? await web.evaluateJavaScript("JSON.stringify([document.readyState,document.body?.dataset.ready,innerWidth,document.body?.scrollWidth,document.querySelector('#stamp')?.textContent])") as? String
            throw Problem("Report failed to become ready \(web.url?.lastPathComponent ?? "none") \(web.bounds) \(detail ?? "no DOM")")
        }

        func snapshot(_ name:String) async throws {
            try await Task.sleep(for:.milliseconds(260))
            host.layoutSubtreeIfNeeded()
            guard let rep = host.bitmapImageRepForCachingDisplay(in:host.bounds) else { throw Problem("No window bitmap") }
            host.cacheDisplay(in:host.bounds,to:rep)
            // WKWebView lives in another process, so attach its own snapshot
            // at its actual frame inside the hosting view.
            let image = try await web.takeSnapshot(configuration:nil)
            let box = web.convert(web.bounds,to:nil)
            let scene = NSImage(size:rect.size)
            scene.lockFocus()
            rep.draw(in:rect)
            image.draw(in:box)
            scene.unlockFocus()
            guard let tiff = scene.tiffRepresentation,let bitmap = NSBitmapImageRep(data:tiff),
                  let png = bitmap.representation(using:.png,properties:[:]) else { throw Problem("No preview") }
            try png.write(to:target.appendingPathComponent(name+".png"))
        }

        await model.load(model.engine.demo)
        try await ready(model.report)
        guard let data = model.info,data.frames == 97,model.settings.period == "0.8",
              model.settings.wall,model.settings.vascular,model.settings.spectrum else { throw Problem("Sample metadata not loaded") }
        try await snapshot("example")
        _ = try await web.evaluateJavaScript("document.querySelector('[data-tab=pod]').click()")
        _ = try await web.evaluateJavaScript("document.querySelector('#export').click()")
        try await Task.sleep(for:.milliseconds(300))
        _ = try await web.evaluateJavaScript("document.querySelector('#csv').click()")
        var exports:[URL]=[]
        for _ in 0..<100 {
            exports = try fm.contentsOfDirectory(at:target,includingPropertiesForKeys:nil)
                .filter { $0.lastPathComponent.hasPrefix("eonpost-pod") }
            if Set(exports.map(\.pathExtension)) == ["png","csv"] { break }
            try await Task.sleep(for:.milliseconds(60))
        }
        guard let image = exports.first(where:{$0.pathExtension=="png"}),NSImage(contentsOf:image) != nil,
              let csv = exports.first(where:{$0.pathExtension=="csv"}),
              try String(contentsOf:csv,encoding:.utf8).split(separator:"\n").count == 97 else {
            throw Problem("PNG or coefficient CSV download failed")
        }
        model.settings.phase = true
        model.settings.reconstruction = true
        let folder = target.appendingPathComponent("full run")
        await model.run(to:folder)
        try await ready(model.report)
        guard model.folder == folder,model.progress==1,
              let rank = try await web.evaluateJavaScript("JSON.parse(document.getElementById('records').textContent).summary.pod.rank") as? Int,
              rank == 1 else { throw Problem("Phase run failed") }
        guard try await web.evaluateJavaScript("JSON.parse(document.getElementById('records').textContent).summary.verification.verified") as? Bool == true
              else { throw Problem("Source readback failed") }
        guard try await web.evaluateJavaScript("JSON.parse(document.getElementById('records').textContent).summary.verification.pod_holdout_test_frames") as? Int == 24
              else { throw Problem("Held-out cycle not verified") }
        guard try await web.evaluateJavaScript("JSON.parse(document.getElementById('records').textContent).summary.verification.probe_observations") as? Int == 194
              else { throw Problem("Fixed probes not verified") }
        _ = try await web.evaluateJavaScript("document.querySelector('[data-tab=probes]').click()")
        _ = try await web.evaluateJavaScript("document.querySelector('#trace').value='psd_total_k_psd_m2_s2_Hz'; document.querySelector('#trace').dispatchEvent(new Event('change'))")
        guard try await web.evaluateJavaScript("document.querySelector('#chartNote').textContent.includes('Hz')") as? Bool == true else {
            throw Problem("Probe spectrum not available")
        }
        try await snapshot("probe-psd")
        _ = try await web.evaluateJavaScript("document.querySelector('[data-tab=holdout]').click()")
        try await snapshot("holdout")
        _ = try await web.evaluateJavaScript("document.querySelector('#csv').click()")
        let holdoutCSV = target.appendingPathComponent("eonpost-holdout-rank_rms.csv")
        for _ in 0..<100 {
            if fm.fileExists(atPath:holdoutCSV.path) { break }
            try await Task.sleep(for:.milliseconds(60))
        }
        let table = try String(contentsOf:holdoutCSV,encoding:.utf8).split(separator:"\n")
        guard table.count == 3, table[0].contains("rank,test_rank_rms_m/s,train_rank_rms_m/s"),
              table[2].hasPrefix("1,") else { throw Problem("Held-out rank CSV download failed") }
        _ = try await web.evaluateJavaScript("document.querySelector('[data-tab=pod]').click()")
        try await snapshot("result")

        let abort = target.appendingPathComponent("cancelled")
        let task = Task { await model.run(to:abort) }
        for _ in 0..<200 {
            try await Task.sleep(for:.milliseconds(20))
            if model.busy && model.progress >= 0.03 { model.engine.cancel();break }
        }
        await task.value
        guard !fm.fileExists(atPath:abort.path),model.error == nil,model.folder == folder,
              try !fm.contentsOfDirectory(atPath:target.path).contains(where:{$0.hasPrefix(".eonpost-")})
        else { throw Problem("Cancellation left a partial report or lost the prior report") }

        if args.count>3 {
            await model.load(URL(fileURLWithPath:args[3]))
            try await ready(model.report)
            guard model.preview,model.folder == nil else { throw Problem("Expected a clean preview") }
            try await snapshot("preview")
        }
    }
}
