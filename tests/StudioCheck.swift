// Compile with EONStudio/macOS/Sources/Dataset.swift to test the actual consumer.
import Foundation

@main
struct StudioCheck {
    static func main() throws {
        for path in CommandLine.arguments.dropFirst() {
            let data = try Dataset(root: URL(fileURLWithPath: path, isDirectory: true))
            guard !data.isPaired else { throw StudioFailure("Expected one analysis frame") }
            var checks = 0
            for name in data.index.fields {
                for cut in [false, true] {
                    let surface = try data.frame(0, solid: false, field: name, cut: cut, locked: true)
                    guard surface.field == name, !surface.triangles.isEmpty,
                          surface.vertices.allSatisfy({ $0.w.isFinite && (0...1).contains($0.w) })
                    else { throw StudioFailure("Inconsistent scene or field " + name) }
                    checks += 1
                }
            }
            print("EONStudio loaded \(data.index.count) nodes in \(checks) surface/field combinations")
        }
    }
}
