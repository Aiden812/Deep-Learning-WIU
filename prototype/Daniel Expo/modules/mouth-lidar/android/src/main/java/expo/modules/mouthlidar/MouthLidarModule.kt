package expo.modules.mouthlidar

import android.content.Intent
import android.os.Bundle
import com.google.ar.core.ArCoreApk
import expo.modules.kotlin.Promise
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition

/** Android twin of the iOS MouthLidar module: same JS surface (capabilityAsync /
 *  recordAsync / stopAsync / progress events). Instead of ARKit it drives ARCore —
 *  see CaptureActivity, which records upright JPEG frames + per-frame camera->world
 *  poses + intrinsics (ARCore Depth API when the device supports it) into the exact
 *  manifest.jsonl bundle the server's ARKit ingest already understands. */
class MouthLidarModule : Module() {

  private var pending: Promise? = null

  override fun definition() = ModuleDefinition {
    Name("MouthLidar")

    Events("progress")

    AsyncFunction("capabilityAsync") { promise: Promise ->
      val activity = appContext.currentActivity
      if (activity == null) {
        promise.resolve(mapOf("ar" to false, "lidar" to false))
        return@AsyncFunction
      }
      var ar = false
      try {
        // ARCore 1.4x+ exposes checkAvailability with explicit enum states; any
        // SUPPORTED_* means the phone can run AR (install prompt handled in CaptureActivity).
        val avail = ArCoreApk.getInstance().checkAvailability(activity)
        ar = avail.name.startsWith("SUPPORTED")
      } catch (_: Throwable) {
        ar = false
      }
      // "lidar" stays false on Android: metric scale comes from ARCore VIO instead,
      // and the optional Depth API is reported with the recording (has_depth).
      promise.resolve(mapOf("ar" to ar, "lidar" to false))
    }

    AsyncFunction("recordAsync") { options: Map<String, Any?>?, promise: Promise ->
      val activity = appContext.currentActivity
      if (activity == null) {
        promise.reject("NO_ACTIVITY", "No activity to host the camera", null)
        return@AsyncFunction
      }
      if (CaptureHub.recording) {
        promise.reject("BUSY", "A recording is already running", null)
        return@AsyncFunction
      }
      pending = promise
      CaptureHub.onResult = { bundle ->
        val p = pending
        pending = null
        CaptureHub.onResult = null
        if (p != null && bundle != null) {
          val err = bundle.getString("error")
          if (err != null) p.reject("CAPTURE", err, null)
          else p.resolve(
            mapOf(
              "path" to bundle.getString("path"),
              "frames" to bundle.getInt("frames"),
              "seconds" to bundle.getDouble("seconds"),
              "has_depth" to bundle.getBoolean("has_depth"),
              "lidar" to false
            )
          )
        }
      }
      CaptureHub.onProgress = { frames, secs ->
        sendEvent("progress", mapOf("frames" to frames, "seconds" to secs))
      }
      val intent = Intent(activity, CaptureActivity::class.java)
      intent.putExtra("maxSeconds", (options?.get("maxSeconds") as? Number)?.toFloat() ?: 30f)
      intent.putExtra("maxFrames", (options?.get("maxFrames") as? Number)?.toInt() ?: 160)
      intent.putExtra("minInterval", (options?.get("minInterval") as? Number)?.toFloat() ?: 0.25f)
      activity.startActivity(intent)
    }

    AsyncFunction("stopAsync") { promise: Promise ->
      CaptureHub.stopRequested = true
      promise.resolve(mapOf("frames" to CaptureHub.frames))
    }
  }
}

/** Decoupled signalling between the module and the standalone capture Activity. */
object CaptureHub {
  @Volatile var recording = false
  @Volatile var stopRequested = false
  @Volatile var frames = 0
  var onResult: ((Bundle?) -> Unit)? = null
  var onProgress: ((Int, Double) -> Unit)? = null
}
