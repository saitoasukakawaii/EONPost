// Offline WebKit test. Inject only into a report built by the test suite.
import AppKit
import WebKit

@MainActor
final class Check: NSObject, WKNavigationDelegate {
    let web: WKWebView
    let folder: URL
    let source: URL
    let window: NSWindow

    init(source: URL, folder: URL, width: Int, height: Int) {
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        config.userContentController.addUserScript(WKUserScript(source: """
            window.testFailures = [];
            addEventListener('error', e => window.testFailures.push([e.message,e.lineno].join(' ')));
            addEventListener('unhandledrejection', e => window.testFailures.push(String(e.reason)));
            """,injectionTime:.atDocumentStart,forMainFrameOnly:true))
        let rect = NSRect(x: 0,y: 0,width: width,height: height)
        self.web = WKWebView(frame: rect,configuration: config)
        window = NSWindow(contentRect:rect,styleMask:[.borderless],backing:.buffered,defer:false)
        window.contentView = web
        self.folder = folder
        self.source = source
        super.init()
        web.navigationDelegate = self
        web.loadFileURL(source,allowingReadAccessTo:source)
    }

    func js(_ input: String) async throws -> String {
        let value = try await web.evaluateJavaScript(input)
        return value as? String ?? ""
    }

    func snapshot(_ name: String) async throws {
        try await Task.sleep(nanoseconds: 150_000_000)
        let data = try await js("""
        JSON.stringify({tab:document.querySelector('#tabs .active')?.dataset.tab,
          field:document.querySelector('#field').value, width:document.body.scrollWidth,
          viewport:innerWidth, info:document.querySelector('#stamp').textContent,
          errors:window.testFailures})
        """)
        print(name,data)
        let check = try await js("""
        document.body.dataset.ready==='true'&&window.testFailures.length===0&&
          document.body.scrollWidth<=innerWidth+2&&document.querySelector('#stamp').textContent?'pass':'fail'
        """)
        let image = try await web.takeSnapshot(configuration:nil)
        guard let tiff = image.tiffRepresentation,let bitmap=NSBitmapImageRep(data:tiff),
              let png=bitmap.representation(using:.png,properties:[:]) else { exit(3) }
        try png.write(to:folder.appendingPathComponent(name+".png"))
        if check != "pass" { exit(4) }
    }

    func webView(_ view: WKWebView, didFinish navigation: WKNavigation!) {
        Task { @MainActor in
            do {
                try await self.snapshot("flow")
                let names = try await js("Array.from(document.querySelectorAll('#tabs button')).map(b=>b.dataset.tab).join(',')")
                for tab in names.split(separator:",") {
                    _ = try await js("document.querySelector('[data-tab=\(tab)]').click()")
                    if tab != "flow" { try await snapshot(String(tab)) }
                    _ = try await js("""
                    (()=>{const field=document.querySelector('#field');
                       for(const option of field.options){
                         field.value=option.value;field.dispatchEvent(new Event('change'));
                         if(!document.querySelector('#stamp').textContent ||
                            !Number.isFinite(Number(document.querySelector('#min').textContent)) ||
                            !Number.isFinite(Number(document.querySelector('#max').textContent))) {
                             throw new Error('Invalid limits for '+option.value);
                         }
                       }
                       for(const id of ['trace']) {
                         const sel=document.getElementById(id);
                         if(!document.querySelector('#trend').hidden){
                            for(const option of Array.from(sel.options)){
                                sel.value=option.value;sel.dispatchEvent(new Event('change'));
                                if(document.querySelector('#graph').innerHTML.includes('NaN'))
                                    throw new Error('Invalid curve '+option.value);
                            }
                         }
                       }
                       document.querySelectorAll('#geometry button:not([hidden])').forEach(b=>b.click());
                       document.querySelectorAll('.mode').forEach(b=>b.click());
                       if(!document.querySelector('#playbar').hidden)document.querySelector('#next').click();
                       return 'checked';})()
                    """)
                    if tab == "flow" { try await snapshot("alt") }
                    if tab == "pod" || tab == "dmd" {
                        let result = try await js("""
                        (()=>{const f=document.getElementById("field");
                        f.value="motionX";f.dispatchEvent(new Event("change"));
                        const cursor=document.getElementById("time"),old=cursor.value;
                        document.getElementById("next").click();
                        return !document.getElementById("playbar").hidden&&old!==cursor.value?"pass":"fail";})()
                        """)
                        if result != "pass" { print("Motion control failed"); exit(7) }
                        try await snapshot(String(tab)+"-motion")
                    }
                }
                _ = try await js("document.querySelector('#details').click()")
                try await snapshot("details")
                print("WebKit report controls passed")
                exit(0)
            } catch { print(error);exit(2) }
        }
    }
}

@main
struct ReportCheck {
    @MainActor static func main() throws {
        let args=CommandLine.arguments
        let app=NSApplication.shared
        app.setActivationPolicy(.prohibited)
        let folder=URL(fileURLWithPath:args[2],isDirectory:true)
        try FileManager.default.createDirectory(at:folder,withIntermediateDirectories:true)
        let job=Check(source:URL(fileURLWithPath:args[1]),folder:folder,
                      width:Int(args[3])!,height:Int(args[4])!)
        DispatchQueue.main.asyncAfter(deadline:.now()+60){print("Timed out");exit(5)}
        withExtendedLifetime(job){app.run()}
    }
}
