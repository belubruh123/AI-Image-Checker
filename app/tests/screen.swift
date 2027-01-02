// Tries the app on the real screen of a Mac, with stand_in.onnx instead of the network:
//   swift tests/screen.swift PROGRAM tests/stand_in.onnx
// It shows two pictures, presses the hotkey, looks at the screen, moves the pictures and looks again.
import AppKit

let program = CommandLine.arguments[1], model = CommandLine.arguments[2]
let application = NSApplication.shared
application.setActivationPolicy(.regular)
let screen = NSScreen.main!, scale = screen.backingScaleFactor

func wait(_ seconds: Double) { RunLoop.main.run(until: Date().addingTimeInterval(seconds)) }

@discardableResult func run(_ path: String, _ arguments: [String]) -> String {
    let p = Process(), pipe = Pipe()
    p.executableURL = URL(fileURLWithPath: path); p.arguments = arguments; p.standardOutput = pipe
    try! p.run()
    let out = pipe.fileHandleForReading.readDataToEndOfFile()
    p.waitUntilExit()
    return String(decoding: out, as: UTF8.self)
}

func noise(_ w: Int, _ h: Int) -> NSImage {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: w, pixelsHigh: h, bitsPerSample: 8, samplesPerPixel: 4,
        hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: w * 4, bitsPerPixel: 32)!
    // Never as red as a box, because those pixels are counted below.
    for i in 0..<w * h * 4 { rep.bitmapData![i] = i % 4 == 3 ? 255 : UInt8.random(in: 20..<170) }
    let image = NSImage(size: NSSize(width: CGFloat(w) / scale, height: CGFloat(h) / scale))
    image.addRepresentation(rep)
    return image
}

/// Share of black pixels, and number of pixels in about the colour of an "AI" box.
func look(_ name: String) -> (black: Double, box: Int) {
    run("/usr/sbin/screencapture", ["-x", name + ".png"])
    guard let data = try? Data(contentsOf: URL(fileURLWithPath: name + ".png")), let rep = NSBitmapImageRep(data: data),
        let p = rep.bitmapData else { return (1, -1) }
    let step = rep.bitsPerPixel / 8
    var black = 0, box = 0
    for y in 0..<rep.pixelsHigh {
        for x in 0..<rep.pixelsWide {
            let at = y * rep.bytesPerRow + x * step, r = Int(p[at]), g = Int(p[at + 1]), b = Int(p[at + 2])
            if r + g + b < 12 { black += 1 }
            if abs(r - 214) < 30 && abs(g - 48) < 30 && abs(b - 62) < 30 { box += 1 }
        }
    }
    return (Double(black) / Double(rep.pixelsHigh * rep.pixelsWide), box)
}

let window = NSWindow(contentRect: screen.frame, styleMask: .borderless, backing: .buffered, defer: false)
window.backgroundColor = NSColor(white: 0.95, alpha: 1)
let pictures = [0, 1].map { i -> NSImageView in
    // The second one lies partly under the app's own window, which must not change its box.
    let corner = NSPoint(x: screen.frame.width - 360, y: screen.frame.height - 360)
    let v = NSImageView(frame: NSRect(origin: i == 0 ? NSPoint(x: 80, y: 240) : corner, size: NSSize(width: 300, height: 260)))
    v.image = noise(Int(300 * scale), Int(260 * scale))
    window.contentView!.addSubview(v)
    return v
}
window.makeKeyAndOrderFront(nil)
application.activate(ignoringOtherApps: true)
wait(2)

let app = Process()
app.executableURL = URL(fileURLWithPath: program); app.arguments = ["--model", model]
try! app.run()

func seconds() -> Double {
    run("/bin/ps", ["-o", "time=", "-p", String(app.processIdentifier)]).trimmingCharacters(in: .whitespacesAndNewlines)
        .split(separator: ":").reduce(0) { $0 * 60 + (Double($1) ?? 0) }
}
func cpu(_ time: Double) -> Int { let a = seconds(); wait(time); return Int((100 * (seconds() - a) / time).rounded()) }
func press() {
    for down in [true, false] {
        let e = CGEvent(keyboardEventSource: nil, virtualKey: 2, keyDown: down)!
        e.flags = [.maskCommand, .maskShift]; e.post(tap: .cghidEventTap)
    }
}

wait(8)
let waiting = cpu(5), before = look("before")
var key = "sent as an event"
press(); wait(3)
if look("shown").box <= before.box {
    key = "sent by System Events"
    run("/usr/bin/osascript", ["-e", "tell application \"System Events\" to keystroke \"d\" using {command down, shift down}"]); wait(3)
}
let shown = look("shown"), watching = cpu(5), still = look("still")
for p in pictures { p.frame.origin.y -= 80 }
wait(2)
let moved = look("moved"), after = cpu(5), alive = app.isRunning
app.terminate()
let f = { (v: Double) in String(format: "%.3f", v) }
print("::notice title=Screen test::CPU, % of one core: waiting \(waiting), boxes shown \(watching), after \(after). "
    + "Black share of the screen: \(f(before.black)), \(f(shown.black)). Box pixels: before \(before.box), shown \(shown.box), "
    + "5 s later \(still.box), after moving \(moved.box). Alive: \(alive). Key \(key). Scale \(scale)")
// A small copy of the screen, so that a failure can be seen without downloading anything.
run("/usr/bin/sips", ["-Z", "480", "-s", "format", "jpeg", "-s", "formatOptions", "35", "shown.png", "--out", "small.jpg"])
if let small = try? Data(contentsOf: URL(fileURLWithPath: "small.jpg")) {
    let text = Array(small.base64EncodedString()), part = 4000 // GitHub cuts off longer ones, and keeps ten at most
    for i in 0..<min(8, (text.count + part - 1) / part) {
        print("::notice title=Picture \(i)::\(String(text[i * part..<min(text.count, (i + 1) * part)]))")
    }
}
let ok = alive && shown.box > before.box + 2000 && still.box > before.box + 2000 && moved.box <= before.box
    && shown.black < before.black + 0.05 && waiting < 5 && after < 5
if !ok { print("::error title=Screen test::It does not behave as it should."); exit(1) }
