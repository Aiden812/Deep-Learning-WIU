import ExpoModulesCore
import ARKit
import AVFoundation
import CoreImage
import ImageIO
import MobileCoreServices

/// The app is portrait-locked. ARKit supplies a landscape sensor image; rotate both
/// rasters 90° clockwise and express the calibration and pose in that same camera frame.
public final class MouthLidarModule: Module {
  private let queue = DispatchQueue(label: "mouthlidar.recorder")
  private let ci = CIContext(options: nil)
  private lazy var callbacks = CaptureDelegate(owner: self)
  private var session: ARSession?
  // All mutable recording state is confined to queue, including permission/timeout results.
  private var directory: URL?
  private var recordPromise: Promise?
  private var manifest = ""
  private var frameCount = 0
  private var depthCount = 0
  private var firstTimestamp: TimeInterval?
  private var lastTimestamp = -Double.infinity
  private var options = RecordOptions()

  private static var supportsDepth: Bool {
    ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth)
  }

  public func definition() -> ModuleDefinition {
    Name("MouthLidar")
    Events("progress")
    AsyncFunction("capabilityAsync") { () -> [String: Bool] in
      ["ar": ARWorldTrackingConfiguration.isSupported, "lidar": Self.supportsDepth]
    }
    AsyncFunction("recordAsync") { (options: RecordOptions, promise: Promise) in
      self.queue.async { self.start(options, promise: promise) }
    }
    AsyncFunction("stopAsync") { (promise: Promise) in
      self.queue.async { self.finish(stop: promise) }
    }
    OnDestroy {
      self.queue.async { self.abort("E_CANCELLED", "Recorder was closed.") }
    }
  }

  private func start(_ options: RecordOptions, promise: Promise) {
    guard ARWorldTrackingConfiguration.isSupported else {
      promise.reject("E_NO_AR", "ARKit isn't available on this device."); return
    }
    guard recordPromise == nil else {
      promise.reject("E_BUSY", "A recording is already running."); return
    }
    guard options.maxSeconds.isFinite, options.maxSeconds > 0, options.maxSeconds <= 3600,
          options.maxFrames > 0, options.maxFrames <= 30000,
          options.minInterval.isFinite, options.minInterval >= 0 else {
      promise.reject("E_OPTIONS", "Invalid recording duration, frame count or interval."); return
    }
    let dir = FileManager.default.temporaryDirectory
      .appendingPathComponent("mouthlidar-\(UUID().uuidString)", isDirectory: true)
    directory = dir
    recordPromise = promise
    self.options = options
    manifest = ""; frameCount = 0; depthCount = 0
    firstTimestamp = nil; lastTimestamp = -.infinity
    do {
      try FileManager.default.createDirectory(at: dir.appendingPathComponent("frames"), withIntermediateDirectories: true)
    } catch { abort("E_STORAGE", error.localizedDescription); return }
    AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
      guard let self else { return }
      self.queue.async {
        guard self.directory == dir else { return } // already stopped, possibly restarted
        guard granted else { self.abort("E_NO_PERM", "Camera access was denied."); return }
        let config = ARWorldTrackingConfiguration()
        if Self.supportsDepth { config.frameSemantics.insert(.smoothedSceneDepth) }
        let session = ARSession()
        self.session = session
        session.delegate = self.callbacks
        session.delegateQueue = self.callbacks.queue
        session.run(config)
        self.queue.asyncAfter(deadline: .now() + options.maxSeconds) { [weak self] in
          guard let self, self.directory == dir else { return }
          self.finish()
        }
      }
    }
  }

  private func clear() {
    session?.delegate = nil; session?.pause(); session = nil
    if let dir = directory { try? FileManager.default.removeItem(at: dir) }
    directory = nil; recordPromise = nil; manifest = ""
  }

  private func abort(_ code: String, _ message: String, stop: Promise? = nil) {
    let record = recordPromise
    clear()
    record?.reject(code, message); stop?.reject(code, message)
  }

  private func finish(stop: Promise? = nil) {
    guard let dir = directory, let record = recordPromise else { stop?.resolve(["frames": 0]); return }
    guard frameCount > 0 else {
      // Early stop while permission is pending still acknowledges the stop, but there is no bundle.
      abort("E_NO_FRAMES", "No camera frames were captured."); stop?.resolve(["frames": 0]); return
    }
    session?.pause()
    do {
      try manifest.write(to: dir.appendingPathComponent("manifest.jsonl"), atomically: true, encoding: .utf8)
    } catch { abort("E_STORAGE", error.localizedDescription, stop: stop); return }
    let zip = dir.deletingLastPathComponent().appendingPathComponent(dir.lastPathComponent + ".zip")
    guard ZipWriter.create(dir: dir, dest: zip) else {
      abort("E_ZIP", "Couldn't package the recording.", stop: stop); return
    }
    let result: [String: Any] = ["path": zip.absoluteString, "frames": frameCount,
                                 "seconds": lastTimestamp - (firstTimestamp ?? lastTimestamp),
                                 "has_depth": depthCount > 0, "lidar": Self.supportsDepth]
    clear()
    record.resolve(result); stop?.resolve(result)
  }

  // ARKit delegates must be NSObjects; Expo Module is not one. Drop frames rather than
  // holding ARKit camera buffers while JPEG encoding or packaging is in progress.
  private final class CaptureDelegate: NSObject, ARSessionDelegate {
    let queue = DispatchQueue(label: "mouthlidar.ar")
    let slot = DispatchSemaphore(value: 1)
    weak var owner: MouthLidarModule?
    init(owner: MouthLidarModule) { self.owner = owner }
    func session(_ session: ARSession, didUpdate frame: ARFrame) {
      guard let owner, slot.wait(timeout: .now()) == .success else { return }
      owner.queue.async {
        defer { self.slot.signal() }
        guard session === owner.session else { return }
        autoreleasepool { owner.capture(frame) }
      }
    }
    func session(_ session: ARSession, didFailWithError error: Error) {
      fail(session, error.localizedDescription)
    }
    func sessionWasInterrupted(_ session: ARSession) { fail(session, "Camera session was interrupted.") }
    private func fail(_ session: ARSession, _ message: String) {
      guard let owner else { return }
      owner.queue.async {
        guard session === owner.session else { return }
        owner.abort("E_AR", message)
      }
    }
  }

  private func capture(_ frame: ARFrame) {
    guard let dir = directory, frame.timestamp - lastTimestamp >= options.minInterval else { return }
    let start = firstTimestamp ?? frame.timestamp
    firstTimestamp = start
    let secs = frame.timestamp - start
    let stem = String(format: "frames/color_%04d", frameCount)
    let color = stem + ".jpg"
    let cam = frame.camera
    let image = CIImage(cvPixelBuffer: frame.capturedImage).oriented(.right)
    guard let cg = ci.createCGImage(image, from: image.extent),
          let dest = CGImageDestinationCreateWithURL(dir.appendingPathComponent(color) as CFURL,
                                                     kUTTypeJPEG as CFString, 1, nil) else {
      abort("E_STORAGE", "Couldn't create colour frame."); return
    }
    CGImageDestinationAddImage(dest, cg, nil)
    guard CGImageDestinationFinalize(dest) else { abort("E_STORAGE", "Couldn't save colour frame."); return }
    let tracking: String
    switch cam.trackingState {
    case .normal: tracking = "normal"
    case .limited: tracking = "limited"
    case .notAvailable: tracking = "none"
    @unknown default: tracking = "none"
    }
    var entry: [String: Any] = ["i": frameCount, "secs": secs, "tracking": tracking,
                                "color": color, "depth": "none.png", "pose": Self.portraitPose(cam.transform),
                                "intrinsics": Self.portraitIntrinsics(cam, width: cg.height, height: cg.width)]
    if let pb = frame.smoothedSceneDepth?.depthMap {
      let depth = stem + ".png"
      guard writeDepth(pb, to: dir.appendingPathComponent(depth)) else {
        abort("E_DEPTH", "Couldn't encode depth frame."); return
      }
      entry["depth"] = depth
      entry["depth_intrinsics"] = Self.portraitIntrinsics(cam, width: CVPixelBufferGetWidth(pb),
                                                         height: CVPixelBufferGetHeight(pb))
      depthCount += 1
    }
    do {
      manifest += String(decoding: try JSONSerialization.data(withJSONObject: entry), as: UTF8.self) + "\n"
    } catch { abort("E_MANIFEST", error.localizedDescription); return }
    frameCount += 1
    lastTimestamp = frame.timestamp
    if frameCount % 3 == 0 { sendEvent("progress", ["frames": frameCount, "seconds": secs]) }
    if frameCount >= options.maxFrames { finish() }
  }

  /// Calibration is in pixels at imageResolution. Scale to the unrotated raster first;
  /// the portrait pixel is (h - 1 - v, u), with swapped focal lengths and dimensions.
  private static func portraitIntrinsics(_ cam: ARCamera, width: Int, height: Int) -> [String: Any] {
    let sx = Double(width) / Double(cam.imageResolution.width)
    let sy = Double(height) / Double(cam.imageResolution.height)
    let k = cam.intrinsics.columns
    return ["fx": Double(k.1.y) * sy, "fy": Double(k.0.x) * sx,
            "cx": Double(height - 1) - Double(k.2.y) * sy, "cy": Double(k.2.x) * sx,
            "width": height, "height": width]
  }

  /// ARKit axes are right/up/back. After a clockwise image turn, portrait camera
  /// +X points along sensor +Y, +Y along sensor -X. Python applies the OpenCV flip.
  private static func portraitPose(_ transform: simd_float4x4) -> [Double] {
    let (x, y, z, position) = transform.columns
    let portrait = simd_float4x4(columns: (y, -x, z, position))
    return (0..<4).flatMap { row in (0..<4).map { col in Double(portrait[col][row]) } }
  }

  /// Convert stride-padded Float32 metres to an upright, single-channel 16-bit PNG.
  private func writeDepth(_ pb: CVPixelBuffer, to url: URL) -> Bool {
    let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
    guard w > 0, h > 0, CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_DepthFloat32,
          CVPixelBufferLockBaseAddress(pb, .readOnly) == kCVReturnSuccess else { return false }
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(pb) else { return false }
    let stride = CVPixelBufferGetBytesPerRow(pb)
    var pixels = [UInt16](repeating: 0, count: w * h)
    for y in 0..<h {
      let row = base.advanced(by: y * stride).assumingMemoryBound(to: Float32.self)
      for x in 0..<w {
        let metres = row[x]
        guard metres.isFinite, metres > 0 else { continue }
        pixels[x * h + h - 1 - y] = UInt16(min(65535, (metres * 1000).rounded())).bigEndian
      }
    }
    let data = pixels.withUnsafeBytes { Data($0) }
    guard let provider = CGDataProvider(data: data as CFData),
          let img = CGImage(width: h, height: w, bitsPerComponent: 16, bitsPerPixel: 16,
                            bytesPerRow: h * 2, space: CGColorSpaceCreateDeviceGray(),
                            bitmapInfo: .byteOrder16Big, provider: provider, decode: nil,
                            shouldInterpolate: false, intent: .defaultIntent),
          let dest = CGImageDestinationCreateWithURL(url as CFURL, kUTTypePNG as CFString, 1, nil)
    else { return false }
    CGImageDestinationAddImage(dest, img, nil)
    return CGImageDestinationFinalize(dest)
  }
}

private struct RecordOptions: Record {
  @Field var maxSeconds: Double = 45
  @Field var maxFrames: Int = 300
  @Field var minInterval: Double = 0.18
}
