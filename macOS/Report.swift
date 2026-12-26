import AppKit
import SwiftUI
import WebKit

// Only the generated report gets file access. Generated HTML has a separate CSP.
// Blob downloads still need an explicit save location chosen by the operator.
@MainActor
final class ReportController: NSObject, WKNavigationDelegate, WKDownloadDelegate {
    let web: WKWebView
    var current: URL?
    var failure: ((String) -> Void)?
    var saveDestination: ((String) -> URL?)?
    private var downloads: [ObjectIdentifier: WKDownload] = [:]

    override init() {
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        web = WKWebView(frame:.zero, configuration:configuration)
        super.init()
        web.navigationDelegate = self
        web.allowsBackForwardNavigationGestures = false
    }

    func show(_ url: URL) {
        guard current != url else { return }
        current = url
        web.loadFileURL(url, allowingReadAccessTo:url)
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping @MainActor @Sendable (WKNavigationActionPolicy) -> Void) {
        if action.shouldPerformDownload && action.request.url?.scheme == "blob" {
            decisionHandler(.download)
        } else if action.request.url?.standardizedFileURL == current?.standardizedFileURL {
            decisionHandler(.allow)
        } else {
            decisionHandler(.cancel)
        }
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction,
                 didBecome download: WKDownload) {
        downloads[ObjectIdentifier(download)] = download
        download.delegate = self
    }

    func download(_ download: WKDownload,decideDestinationUsing response: URLResponse,
                  suggestedFilename: String,
                  completionHandler: @escaping @MainActor @Sendable (URL?) -> Void) {
        let name = URL(fileURLWithPath:suggestedFilename).lastPathComponent
        guard ["csv","png"].contains((name as NSString).pathExtension.lowercased()) else {
            downloads.removeValue(forKey:ObjectIdentifier(download))
            completionHandler(nil)
            return
        }
        if let saveDestination {
            completionHandler(saveDestination(name))
            return
        }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = name
        if panel.runModal() == .OK {
            completionHandler(panel.url)
        } else {
            downloads.removeValue(forKey:ObjectIdentifier(download))
            completionHandler(nil)
        }
    }

    func downloadDidFinish(_ download: WKDownload) {
        downloads.removeValue(forKey:ObjectIdentifier(download))
    }

    func download(_ download: WKDownload,didFailWithError error: Error,resumeData: Data?) {
        if downloads.removeValue(forKey:ObjectIdentifier(download)) != nil {
            failure?(error.localizedDescription)
        }
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!,withError error: Error) {
        if (error as NSError).code != NSURLErrorCancelled { failure?(error.localizedDescription) }
    }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!,
                 withError error: Error) {
        if (error as NSError).code != NSURLErrorCancelled { failure?(error.localizedDescription) }
    }
}

@MainActor
struct LocalReport: NSViewRepresentable {
    let controller: ReportController
    let url: URL
    func makeNSView(context:Context) -> WKWebView { controller.web }
    func updateNSView(_ nsView:WKWebView,context:Context) { controller.show(url) }
}

@MainActor
struct WorkspaceView: View {
    @ObservedObject var model: Workbench
    let controller: ReportController

    var body: some View {
        HStack(spacing:0) {
            if model.inspectorVisible {
                Inspector(model:model,settings:$model.settings)
                Divider()
            }
            VStack(spacing:0) {
                HStack(spacing:13) {
                    Button {
                        model.inspectorVisible.toggle()
                    } label: {
                        Image(systemName:"sidebar.left")
                    }.buttonStyle(.plain).help("显示或隐藏参数")
                    Text(model.folder == nil ? (model.source == model.engine.demo ? "内置样例" : "输入预览") : "分析结果")
                        .font(.system(size:12,weight:.medium)).foregroundStyle(.secondary)
                    if !model.inspectorVisible && model.busy {
                        ProgressView(value:model.progress).frame(maxWidth:150)
                        Text(model.status).font(.caption)
                    }
                    Spacer()
                    if let report = model.report {
                        Button { NSWorkspace.shared.open(report) } label: {
                            Label("浏览器打开",systemImage:"safari")
                        }.disabled(model.busy)
                    }
                    if let folder = model.folder {
                        Button { NSWorkspace.shared.open(folder) } label: {
                            Label("结果目录",systemImage:"folder")
                        }.help(folder.path)
                    }
                }.padding(.horizontal,16).frame(height:43).background(.bar)
                Divider()
                if let message = model.error {
                    HStack(alignment:.top,spacing:12) {
                        Image(systemName:"exclamationmark.triangle.fill").foregroundStyle(.orange)
                        Text(message).font(.callout).textSelection(.enabled).lineLimit(8)
                            .frame(maxWidth:.infinity,alignment:.leading)
                        Button { model.error = nil } label: { Image(systemName:"xmark") }.buttonStyle(.plain)
                    }.padding(14).background(Color.orange.opacity(0.1))
                    Divider()
                }
                if let url = model.report {
                    LocalReport(controller:controller,url:url)
                } else {
                    VStack(spacing:16) {
                        if model.busy { ProgressView().controlSize(.large) }
                        else { Image(systemName:"cube.transparent").font(.system(size:42)).foregroundStyle(.secondary) }
                        Text(model.busy ? model.status : "选择三维流体快照或 EON 算例")
                            .font(.headline).foregroundStyle(.secondary)
                    }.frame(maxWidth:.infinity,maxHeight:.infinity)
                }
            }.frame(maxWidth:.infinity,maxHeight:.infinity)
        }.frame(minWidth:980,minHeight:690)
    }
}
