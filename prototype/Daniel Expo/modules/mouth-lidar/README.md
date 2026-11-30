# mouth-lidar (Expo iOS module)

Headless ARKit recorder for SmileCheck SG's 3D check: colour frames, camera poses and
millimetre depth maps on supported LiDAR devices, bundled as a zip
the `recon3d` server reads directly.

Needs a **development build** — Expo Go does not include custom modules:

```
npm install
npx expo prebuild -p ios
# open the generated iOS/ project in Xcode once so the pod install runs, then
npx expo run:ios
```

Requires macOS with Xcode and an ARKit-capable iPhone. Scene depth requires a
LiDAR-equipped device; an A12+ chip alone does not provide scene depth. Devices
without scene depth record colour frames and camera tracking only. Use a video
upload for a geometry preview on those devices. Expo Go / Android use the video
path (the JS side checks for the module and gets `null` there).

- `ios/MouthLidarModule.swift` — `capabilityAsync`, `recordAsync`, `stopAsync`, `progress` events.
- `ios/ZipWriter.swift` — STORE-method zip (payloads are already JPEG/PNG).
