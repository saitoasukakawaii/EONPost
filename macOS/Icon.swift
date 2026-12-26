import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

// Reuse the three streamline motif of the local report at all Finder sizes.
let root = URL(fileURLWithPath:CommandLine.arguments[1],isDirectory:true)
try FileManager.default.createDirectory(at:root,withIntermediateDirectories:true)
let rgb = CGColorSpace(name:CGColorSpace.sRGB)!
for points in [16,32,128,256,512] {
    for ratio in [1,2] {
        let dim = points*ratio
        let ctx = CGContext(data:nil,width:dim,height:dim,bitsPerComponent:8,bytesPerRow:0,
                            space:rgb,bitmapInfo:CGImageAlphaInfo.premultipliedLast.rawValue)!
        let scale = CGFloat(dim)/1024
        ctx.scaleBy(x:scale,y:scale)
        let path = CGPath(roundedRect:CGRect(x:94,y:94,width:836,height:836),
                          cornerWidth:196,cornerHeight:196,transform:nil)
        ctx.addPath(path)
        ctx.setShadow(offset:CGSize(width:0,height:-14),blur:18,color:CGColor(gray:0,alpha:0.22))
        ctx.setFillColor(CGColor(red:0.02,green:0.31,blue:0.33,alpha:1))
        ctx.fillPath()
        ctx.setShadow(offset:.zero,blur:0,color:nil)
        ctx.addPath(path)
        ctx.clip()
        let stops = [CGColor(red:0.0,green:0.55,blue:0.47,alpha:1),
                     CGColor(red:0.0,green:0.24,blue:0.29,alpha:1)]
        let gradient = CGGradient(colorsSpace:rgb,colors:stops as CFArray,locations:[0,1])!
        ctx.drawLinearGradient(gradient,start:CGPoint(x:384,y:940),end:CGPoint(x:655,y:60),options:[])
        ctx.setLineCap(.round)
        ctx.setLineWidth(dim<=32 ? 64 : 53)
        for (i,color) in [CGColor(red:0.4,green:0.96,blue:0.74,alpha:1),
                          CGColor(red:0.78,green:1.0,blue:0.92,alpha:1),
                          CGColor(gray:1.0,alpha:1)].enumerated() {
            let y = CGFloat(362+150*i)
            ctx.setStrokeColor(color)
            ctx.move(to:CGPoint(x:242,y:y-50))
            ctx.addCurve(to:CGPoint(x:515,y:y),control1:CGPoint(x:335,y:y+60),
                         control2:CGPoint(x:396,y:y+66))
            ctx.addCurve(to:CGPoint(x:782,y:y+50),control1:CGPoint(x:610,y:y-58),
                         control2:CGPoint(x:706,y:y-62))
            ctx.strokePath()
        }
        let name = "icon_\(points)x\(points)" + (ratio == 2 ? "@2x" : "") + ".png"
        let output = CGImageDestinationCreateWithURL(root.appendingPathComponent(name) as CFURL,
                             UTType.png.identifier as CFString,1,nil)!
        CGImageDestinationAddImage(output,ctx.makeImage()!,nil)
        guard CGImageDestinationFinalize(output) else { fatalError("Could not write \(name)") }
    }
}
