import AppKit
import SwiftUI

@main
@MainActor
final class EONPostApplication: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private let model = Workbench(resources:Bundle.main.resourceURL!)
    private let controller = ReportController()
    private var window: NSWindow?
    private var pending: URL?

    static func main() {
        let app = NSApplication.shared
        let delegate = EONPostApplication()
        app.setActivationPolicy(.regular)
        app.delegate = delegate
        withExtendedLifetime(delegate) { app.run() }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        installMenus()
        let screen = NSScreen.main?.visibleFrame.size ?? NSSize(width:1280,height:840)
        let rect = NSRect(x:0,y:0,width:min(screen.width-36,1500),height:min(screen.height-58,1030))
        let win = NSWindow(contentRect:rect, styleMask:[.titled,.closable,.miniaturizable,.resizable],
                           backing:.buffered, defer:false)
        win.title = "EONPost"
        win.isReleasedWhenClosed = false
        win.delegate = self
        win.contentMinSize = NSSize(width:980,height:690)
        let host = NSHostingView(rootView:WorkspaceView(model:model,controller:controller))
        host.sizingOptions = [.minSize]
        win.contentView = host
        win.center()
        win.makeKeyAndOrderFront(nil)
        window = win
        controller.failure = { [weak self] text in self?.model.error = text }
        NSApp.activate(ignoringOtherApps:true)
        let first = pending ?? model.engine.demo
        Task { await model.load(first) }
    }

    func application(_ application: NSApplication,open urls: [URL]) {
        guard let path = urls.first, path.isFileURL else { return }
        if window == nil {
            pending = path
        } else if !model.busy {
            Task { await model.load(path) }
        }
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        if model.busy { model.engine.cancel(); return false }
        return true
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard model.busy else { return .terminateNow }
        model.engine.cancel()
        Task {
            while model.busy { try? await Task.sleep(for:.milliseconds(80)) }
            sender.reply(toApplicationShouldTerminate:true)
        }
        return .terminateLater
    }

    func applicationWillTerminate(_ notification: Notification) { model.clearPreview() }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    @objc func chooseSource() { model.choose() }
    @objc func loadExample() { Task { await model.load(model.engine.demo) } }
    @objc func launch() { model.launch() }

    private func installMenus() {
        let bar = NSMenu()
        func submenu(_ name:String) -> NSMenu {
            let m = NSMenu(title:name)
            let item = NSMenuItem()
            item.submenu = m
            bar.addItem(item)
            return m
        }
        let main = submenu("EONPost")
        main.addItem(withTitle:"关于 EONPost",action:#selector(NSApplication.orderFrontStandardAboutPanel(_:)),keyEquivalent:"")
        main.addItem(.separator())
        main.addItem(withTitle:"隐藏 EONPost",action:#selector(NSApplication.hide(_:)),keyEquivalent:"h")
        main.addItem(withTitle:"退出 EONPost",action:#selector(NSApplication.terminate(_:)),keyEquivalent:"q")
        let file = submenu("文件")
        for (title,key,selector) in [("选择流场…","o",#selector(chooseSource)),
                                       ("载入弯管样例","d",#selector(loadExample)),
                                       ("运行分析…","r",#selector(launch))] {
            file.addItem(withTitle:title,action:selector,keyEquivalent:key).target = self
        }
        file.addItem(.separator())
        file.addItem(withTitle:"关闭窗口",action:#selector(NSWindow.performClose(_:)),keyEquivalent:"w")
        let edit = submenu("编辑")
        for (name,key,action) in [("撤销","z","undo:"),("重做","Z","redo:"),
                                  ("剪切","x","cut:"),("复制","c","copy:"),
                                  ("粘贴","v","paste:"),("全选","a","selectAll:")] {
            edit.addItem(withTitle:name,action:Selector(action),keyEquivalent:key)
        }
        let window = submenu("窗口")
        window.addItem(withTitle:"最小化",action:#selector(NSWindow.performMiniaturize(_:)),keyEquivalent:"m")
        window.addItem(withTitle:"缩放",action:#selector(NSWindow.performZoom(_:)),keyEquivalent:"")
        NSApp.windowsMenu = window
        NSApp.mainMenu = bar
    }
}
