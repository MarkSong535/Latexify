// Generates QR / barcode fixtures with Core Image into tests/fixtures/codes, plus codes.json.
// Run: swift tests/make_codes.swift tests/fixtures/codes
import AppKit
import CoreImage

let out = URL(fileURLWithPath: CommandLine.arguments[1])
try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)

func code(_ filter: String, _ text: String, extra: [String: Any] = [:]) -> CIImage {
    let f = CIFilter(name: filter)!
    f.setValue(text.data(using: .ascii), forKey: "inputMessage")
    for (k, v) in extra { f.setValue(v, forKey: k) }
    return f.outputImage!
}

// Draw codes (scaled by `modulePx`) onto a white canvas with optional text, as on a web page.
func page(_ name: String, size: CGSize, items: [(CIImage, CGPoint, CGFloat)], text: String? = nil) {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(size.width), pixelsHigh: Int(size.height), bitsPerSample: 8,
                               samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    NSColor.white.setFill()
    NSRect(origin: .zero, size: size).fill()
    let ctx = CIContext()
    for (img, origin, module) in items {
        let scaled = img.samplingNearest().transformed(by: CGAffineTransform(scaleX: module, y: module))
        let cg = ctx.createCGImage(scaled, from: scaled.extent)!
        NSGraphicsContext.current!.cgContext.interpolationQuality = .none
        NSGraphicsContext.current!.cgContext.draw(cg, in: CGRect(origin: origin, size: scaled.extent.size))
    }
    if let text {
        (text as NSString).draw(at: NSPoint(x: 20, y: size.height - 40),
                                withAttributes: [.font: NSFont.systemFont(ofSize: 22), .foregroundColor: NSColor.black])
    }
    NSGraphicsContext.restoreGraphicsState()
    try! rep.representation(using: .png, properties: [:])!.write(to: out.appendingPathComponent(name + ".png"))
}

let url = "https://example.com/latexify?q=e%5E%7Bi%5Cpi%7D"
var cases: [[String: Any]] = []
func add(_ name: String, _ truth: [String]) { cases.append(["file": "codes/\(name).png", "kind": "code", "truth": truth]) }

page("qr_large", size: CGSize(width: 420, height: 420), items: [(code("CIQRCodeGenerator", url), CGPoint(x: 40, y: 40), 10)])
add("qr_large", [url])
page("qr_small", size: CGSize(width: 90, height: 90), items: [(code("CIQRCodeGenerator", "WIFI:S:Lab;T:WPA;P:correct-horse;;"), CGPoint(x: 6, y: 6), 2.5)])
add("qr_small", ["WIFI:S:Lab;T:WPA;P:correct-horse;;"])
page("qr_in_page", size: CGSize(width: 900, height: 500),
     items: [(code("CIQRCodeGenerator", "https://arxiv.org/abs/1706.03762"), CGPoint(x: 600, y: 60), 6)],
     text: "Scan the code to open the paper. It is also linked from the course page.")
add("qr_in_page", ["https://arxiv.org/abs/1706.03762"])
page("qr_two", size: CGSize(width: 760, height: 360),
     items: [(code("CIQRCodeGenerator", "first code"), CGPoint(x: 30, y: 40), 9), (code("CIQRCodeGenerator", "second code"), CGPoint(x: 420, y: 40), 9)])
add("qr_two", ["first code", "second code"])
page("code128", size: CGSize(width: 600, height: 200), items: [(code("CICode128BarcodeGenerator", "LTX-2026-0042"), CGPoint(x: 40, y: 40), 3)])
add("code128", ["LTX-2026-0042"])
page("aztec", size: CGSize(width: 300, height: 300), items: [(code("CIAztecCodeGenerator", "hello aztec"), CGPoint(x: 40, y: 40), 8)])
add("aztec", ["hello aztec"])
page("none", size: CGSize(width: 500, height: 200), items: [], text: "No code here, just text.")
add("none", [])

// Tilted and blurry: a code photographed or shown off-axis, or out of focus.
func warped(_ name: String, _ text: String, module: CGFloat, angle: CGFloat = 0, perspective: CGFloat = 0, blur: CGFloat = 0,
            contrast: CGFloat = 1) {
    var img = code("CIQRCodeGenerator", text).samplingNearest().transformed(by: CGAffineTransform(scaleX: module, y: module))
    img = img.composited(over: CIImage(color: .white).cropped(to: img.extent.insetBy(dx: -4 * module, dy: -4 * module)))
    if perspective > 0 {
        let f = CIFilter(name: "CIPerspectiveTransform")!
        f.setValue(img, forKey: kCIInputImageKey)
        let e = img.extent, d = perspective * e.width
        f.setValue(CIVector(x: e.minX + d, y: e.maxY - d * 0.5), forKey: "inputTopLeft")
        f.setValue(CIVector(x: e.maxX - d * 0.3, y: e.maxY), forKey: "inputTopRight")
        f.setValue(CIVector(x: e.minX, y: e.minY), forKey: "inputBottomLeft")
        f.setValue(CIVector(x: e.maxX, y: e.minY + d * 0.4), forKey: "inputBottomRight")
        img = f.outputImage!
    }
    if angle != 0 { img = img.transformed(by: CGAffineTransform(rotationAngle: angle * .pi / 180)) }
    img = img.composited(over: CIImage(color: .white).cropped(to: img.extent.insetBy(dx: -30, dy: -30)))
    if blur > 0 { img = img.clampedToExtent().applyingGaussianBlur(sigma: blur).cropped(to: img.extent) }
    if contrast != 1 { img = img.applyingFilter("CIColorControls", parameters: ["inputContrast": contrast, "inputBrightness": 0.25 * (1 - contrast)]) }
    img = img.transformed(by: CGAffineTransform(translationX: -img.extent.minX, y: -img.extent.minY))
    let cg = CIContext().createCGImage(img, from: img.extent)!
    let rep = NSBitmapImageRep(cgImage: cg)
    try! rep.representation(using: .png, properties: [:])!.write(to: out.appendingPathComponent(name + ".png"))
    add(name, [text])
}
let link = "https://example.org/notes/latexify"
warped("tilt_20", link, module: 6, angle: 20)
warped("tilt_45", link, module: 6, angle: 45)
warped("tilt_perspective", link, module: 6, perspective: 0.18)
warped("tilt_perspective_rot", link, module: 6, angle: -25, perspective: 0.18)
warped("blur_2", link, module: 6, blur: 2)
warped("blur_3", link, module: 6, blur: 3)
warped("blur_4", link, module: 6, blur: 4)
warped("blur_small", link, module: 3, blur: 1.5)
warped("tilt_blur", link, module: 6, angle: 30, blur: 2.5)
warped("perspective_blur", link, module: 6, perspective: 0.15, blur: 2.5)
warped("tilt_blur_3", link, module: 6, angle: 30, blur: 3)
warped("perspective_blur_3", link, module: 6, perspective: 0.15, blur: 3)
warped("low_contrast_blur", link, module: 6, blur: 2, contrast: 0.35)

try! JSONSerialization.data(withJSONObject: cases, options: .prettyPrinted).write(to: out.appendingPathComponent("codes.json"))
print("\(cases.count) code cases")
