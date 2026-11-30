package expo.modules.mouthlidar

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Config
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.CameraNotAvailableException
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.CRC32
import java.util.zip.Deflater
import java.util.zip.DeflaterOutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import org.json.JSONObject
import kotlin.math.ceil

/**
 * Scaniverse-style capture: an ARCore GL surface shows the camera live while a timer
 * samples, per beat: the camera->world pose (OpenGL world convention — same class as
 * ARKit, so the server converts both with one flip), upright 90deg-rotated JPEG frames,
 * matching upright intrinsics, and ARCore Depth API maps when the device has depth.
 * Output is a bundle zip whose manifest.jsonl schema is identical to the iOS module's,
 * so stage_extract/stage_poses ingest Android captures unchanged.
 */
class CaptureActivity : Activity() {

  private var session: Session? = null
  private var glView: GLSurfaceView? = null
  private var renderer: ARRenderer? = null
  private var statusText: TextView? = null
  private var button: Button? = null

  private val handler = Handler(Looper.getMainLooper())
  private lateinit var outDir: File
  private lateinit var framesDir: File
  private lateinit var depthDir: File
  private val manifest = StringBuilder()

  private var maxSecs = 30f
  private var maxFrames = 160
  private var minIntervalMs = 250L
  private var t0Ns = 0L
  private var capturing = false
  private var hasDepth = false
  private var finished = false
  private var installRequested = false

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    maxSecs = intent.getFloatExtra("maxSeconds", 30f)
    maxFrames = intent.getIntExtra("maxFrames", 160)
    minIntervalMs = (intent.getFloatExtra("minInterval", 0.25f) * 1000).toLong().coerceAtLeast(120L)

    val stamp = System.currentTimeMillis()
    outDir = File(cacheDir, "mouthcap_$stamp").apply { mkdirs() }
    framesDir = File(outDir, "frames").apply { mkdirs() }
    depthDir = File(outDir, "depth").apply { mkdirs() }

    val r = ARRenderer()
    renderer = r
    val gl = GLSurfaceView(this)
    gl.setEGLContextClientVersion(2)
    gl.setRenderer(r)
    glView = gl

    val overlay = LinearLayout(this).apply {
      orientation = LinearLayout.VERTICAL
      setPadding(48, 96, 48, 96)
    }
    overlay.addView(
      TextView(this).apply {
        text = "Hold the phone close to your mouth and move SLOWLY in a small circle. Keep the whole mouth in frame."
        setTextColor(0xFFFFFFFF.toInt())
        setBackgroundColor(0x99000000.toInt())
        textSize = 16f
      }
    )
    statusText = TextView(this).apply {
      text = ""
      setTextColor(0xFFFFFFFF.toInt())
      setBackgroundColor(0x99000000.toInt())
      textSize = 14f
    }
    overlay.addView(statusText)
    button = Button(this).apply {
      text = "Start"
      setOnClickListener { if (capturing) CaptureHub.stopRequested = true else startCapture() }
    }
    overlay.addView(
      button,
      LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
        topMargin = 48
      }
    )

    val root = FrameLayout(this)
    root.addView(gl, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
    root.addView(overlay, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT, Gravity.BOTTOM))
    setContentView(root)

    if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
      requestPermissions(arrayOf(Manifest.permission.CAMERA), 1)
    }
  }

  override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
    // resume() is attempted again in onResume; nothing extra needed here.
  }

  override fun onResume() {
    super.onResume()
    var s = session
    if (s == null) {
      // ARCore install dance (2026 API: ArCoreApk.requestInstall, not ArCoreApplier).
      try {
        when (ArCoreApk.getInstance().requestInstall(this, !installRequested)) {
          ArCoreApk.InstallStatus.INSTALL_REQUESTED -> {
            installRequested = true
            return
          }
          else -> Unit
        }
      } catch (e: Throwable) {
        fail("ARCore unavailable: ${e.javaClass.simpleName}. Install “Google Play Services for AR”.")
        return
      }
      try {
        s = Session(this)
        session = s
      } catch (e: Throwable) {
        fail("ARCore unavailable: ${e.javaClass.simpleName}. Install “Google Play Services for AR”.")
        return
      }
      val cfg = Config(s)
      cfg.focusMode = Config.FocusMode.AUTO
      cfg.updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
      cfg.planeFindingMode = Config.PlaneFindingMode.DISABLED
      try {
        if (s.isDepthModeSupported(Config.DepthMode.AUTOMATIC)) cfg.depthMode = Config.DepthMode.AUTOMATIC
      } catch (_: Throwable) {
      }
      // Prefer a high-res CPU-image camera config when offered; default always works.
      try {
        val pick = s.getSupportedCameraConfigs()
          .filter { it.imageSize.width >= 1280 }
          .maxByOrNull { it.imageSize.width.toLong() * it.imageSize.height }
        if (pick != null) s.setCameraConfig(pick)
      } catch (_: Throwable) {
      }
      try {
        s.configure(cfg)
      } catch (e: Throwable) {
        fail("ARCore configure failed: ${e.message}")
        return
      }
    }
    if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
      try {
        s.resume()
        // 2026 API: (displayRotationDegrees, widthPx, heightPx).
        val rot = (windowManager.defaultDisplay.rotation * 90) % 360
        val dm = resources.displayMetrics
        s.setDisplayGeometry(rot, dm.widthPixels, dm.heightPixels)
        glView?.onResume()
        renderer?.paused = false
      } catch (e: CameraNotAvailableException) {
        statusText?.text = "Camera busy — close the other camera app and reopen."
      } catch (e: Throwable) {
        fail("ARCore start failed: ${e.message}")
      }
    }
  }

  override fun onPause() {
    renderer?.paused = true
    glView?.onPause()   // drains the GL thread; poses stop being sampled
    try {
      session?.pause()
    } catch (_: Throwable) {
    }
    super.onPause()
  }

  override fun onDestroy() {
    handler.removeCallbacksAndMessages(null)
    try {
      session?.close()
    } catch (_: Throwable) {
    }
    session = null
    if (!finished) {
      CaptureHub.recording = false
      CaptureHub.onResult?.invoke(bundleOf(null, 0, 0.0, false, "Capture interrupted"))
      CaptureHub.onResult = null
    }
    super.onDestroy()
  }

  private fun startCapture() {
    if (capturing || session == null) return
    capturing = true
    CaptureHub.recording = true
    CaptureHub.stopRequested = false
    CaptureHub.frames = 0
    hasDepth = false
    manifest.setLength(0)
    t0Ns = 0L
    button?.text = "Stop"
    statusText?.text = "Recording…"
    handler.postDelayed(tick, 50L)
  }

  private val tick = object : Runnable {
    override fun run() {
      if (!capturing) return
      val f = renderer?.latestFrame
      val secs = if (f != null) {
        if (t0Ns == 0L) t0Ns = f.timestamp
        (f.timestamp - t0Ns) / 1e9
      } else 0.0
      if (CaptureHub.stopRequested || secs >= maxSecs || CaptureHub.frames >= maxFrames) {
        finishCapture()
        return
      }
      captureOne()
      handler.postDelayed(this, minIntervalMs)
    }
  }

  private fun captureOne() {
    val f = renderer?.latestFrame ?: return
    val cam = f.camera
    if (cam.trackingState != TrackingState.TRACKING) {
      statusText?.text = "move slowly — tracking…"
      return
    }
    val secs = (f.timestamp - t0Ns) / 1e9
    if (t0Ns == 0L) return
    val img = try {
      f.acquireCameraImage()
    } catch (_: Throwable) {
      return
    }
    try {
      val name = String.format("frame_%05d", CaptureHub.frames)
      // upright (portrait) JPEG: sensor buffer is landscape -> rotate 90° CW, like iOS .right
      val nv21 = yuvToNv21(img)
      val yuv = YuvImage(nv21, ImageFormat.NV21, img.width, img.height, null)
      val jpeg = ByteArrayOutputStream()
      yuv.compressToJpeg(Rect(0, 0, img.width, img.height), 92, jpeg)
      val bmp0 = BitmapFactory.decodeByteArray(jpeg.toByteArray(), 0, jpeg.size()) ?: return
      val m = Matrix().apply { postRotate(90f) }
      val bmp = Bitmap.createBitmap(bmp0, 0, 0, bmp0.width, bmp0.height, m, true)
      FileOutputStream(File(framesDir, "$name.jpg")).use { bmp.compress(Bitmap.CompressFormat.JPEG, 88, it) }

      // intrinsics: buffer space -> upright space (90° CW; identical to iOS module formulas)
      val intr = cam.imageIntrinsics
      val fx = intr.focalLength[0]; val fy = intr.focalLength[1]
      val cx = intr.principalPoint[0]; val cy = intr.principalPoint[1]
      val iw = intr.imageDimensions[0]; val ih = intr.imageDimensions[1]
      val fxU = fy; val fyU = fx; val cxU = ih - 1f - cy; val cyU = cx

      // pose: c2w, OpenGL convention, written ROW-MAJOR (server flips to COLMAP)
      val colMaj = FloatArray(16)
      cam.pose.toMatrix(colMaj, 0)
      val rowMaj = FloatArray(16)
      for (rr in 0..3) for (cc in 0..3) rowMaj[rr * 4 + cc] = colMaj[cc * 4 + rr]

      // optional ARCore depth (16-bit millimetres; rotated upright like the color
      // frames; grayscale-16 PNG + manifest depth_intrinsics derived from the upright
      // color K — ARCore depth is registered to the camera image)
      var depthRel = "none"
      var dIntr: JSONObject? = null
      try {
        val d = f.acquireDepthImage16Bits()
        try {
          val sw = d.width; val sh = d.height
          val pl = d.planes[0]
          val buf = pl.buffer
          buf.order(java.nio.ByteOrder.LITTLE_ENDIAN)
          // 90° CW to upright, matching the color bitmap rotation: dst(X=sh-1-y, Y=x)
          val dw = sh; val dh = sw
          val rot = ShortArray(dw * dh)
          for (yy in 0 until sh) for (xx in 0 until sw) {
            rot[xx * dw + (sh - 1 - yy)] = buf.getShort(yy * pl.rowStride + xx * pl.pixelStride)
          }
          writeDepth16Png(rot, dw, dh, File(depthDir, "$name.png"))
          depthRel = "depth/$name.png"
          hasDepth = true
          val dscale = dw.toFloat() / bmp.width
          dIntr = JSONObject()
            .put("fx", fxU * dscale).put("fy", fyU * dscale)
            .put("cx", cxU * dscale).put("cy", cyU * dscale)
            .put("width", dw).put("height", dh)
        } finally {
          d.close()
        }
      } catch (_: Throwable) {
      }

      val line = JSONObject()
      line.put("i", CaptureHub.frames)
      line.put("secs", secs)
      line.put("color", "frames/$name.jpg")
      line.put("depth", depthRel)
      line.put("tracking", "normal")
      line.put("pose", rowMaj.toList())
      val ki = JSONObject()
      ki.put("fx", fxU); ki.put("fy", fyU); ki.put("cx", cxU); ki.put("cy", cyU)
      ki.put("width", bmp.width); ki.put("height", bmp.height)
      line.put("intrinsics", ki)
      if (dIntr != null) line.put("depth_intrinsics", dIntr)
      manifest.append(line.toString()).append('\n')

      CaptureHub.frames += 1
      statusText?.text = "${CaptureHub.frames} frames · ${String.format("%.1f", secs)}s" + if (hasDepth) " · depth on" else ""
      CaptureHub.onProgress?.invoke(CaptureHub.frames, secs)
    } finally {
      img.close()
    }
  }

  private fun finishCapture() {
    capturing = false
    renderer?.paused = true
    glView?.onPause()
    try {
      session?.pause()
    } catch (_: Throwable) {
    }
    val n = CaptureHub.frames
    if (n < 6) {
      CaptureHub.recording = false
      CaptureHub.onResult?.invoke(bundleOf(null, n, 0.0, false, "Only $n tracked frames — hold steadier and capture longer."))
      CaptureHub.onResult = null
      finish()
      return
    }
    File(outDir, "manifest.jsonl").writeText(manifest.toString())
    val zip = File(cacheDir, "mouthscan_$stampTag.zip")
    try {
      zipDir(outDir, zip)
    } catch (e: Throwable) {
      CaptureHub.recording = false
      CaptureHub.onResult?.invoke(bundleOf(null, n, 0.0, false, "Zipping failed: ${e.message}"))
      CaptureHub.onResult = null
      finish()
      return
    }
    finished = true
    CaptureHub.recording = false
    val secs = if (t0Ns != 0L && renderer?.latestFrame != null) (renderer!!.latestFrame!!.timestamp - t0Ns) / 1e9 else 0.0
    CaptureHub.onResult?.invoke(bundleOf("file://" + zip.absolutePath, n, secs, hasDepth, null))
    CaptureHub.onResult = null
    finish()
  }

  private fun fail(msg: String) {
    finished = true
    CaptureHub.recording = false
    CaptureHub.onResult?.invoke(bundleOf(null, 0, 0.0, false, msg))
    CaptureHub.onResult = null
    finish()
  }

  private fun bundleOf(path: String?, frames: Int, secs: Double, depth: Boolean, err: String?): Bundle =
    Bundle().apply {
      if (path != null) putString("path", path)
      putInt("frames", frames)
      putDouble("seconds", secs)
      putBoolean("has_depth", depth)
      if (err != null) putString("error", err)
    }

  private val stampTag get() = outDir.name.substringAfter("mouthcap_")

  /** YUV_420_888 (any strides) -> NV21 (Y + interleaved V,U). */
  private fun yuvToNv21(image: android.media.Image): ByteArray {
    val w = image.width; val h = image.height
    val yP = image.planes[0]; val uP = image.planes[1]; val vP = image.planes[2]
    val nv = ByteArray(w * h * 3 / 2)
    var pos = 0
    val yRow = ByteArray(yP.rowStride)
    for (yy in 0 until h) {
      yP.buffer.position(yy * yP.rowStride)
      yP.buffer.get(yRow, 0, minOf(yP.rowStride, yP.buffer.remaining()))
      for (xx in 0 until w) nv[pos++] = yRow[yy * yP.rowStride + xx]  // pixelStride of Y is 1
    }
    val vuRows = h / 2; val vuCols = w / 2
    val vRow = ByteArray(vP.rowStride); val uRow = ByteArray(uP.rowStride)
    var p = w * h
    for (yy in 0 until vuRows) {
      vP.buffer.position(yy * vP.rowStride); vP.buffer.get(vRow, 0, minOf(vP.rowStride, vP.buffer.remaining()))
      uP.buffer.position(yy * uP.rowStride); uP.buffer.get(uRow, 0, minOf(uP.rowStride, uP.buffer.remaining()))
      for (xx in 0 until vuCols) {
        nv[p++] = vRow[yy * vP.rowStride + xx * vP.pixelStride]
        nv[p++] = uRow[yy * uP.rowStride + xx * uP.pixelStride]
      }
    }
    return nv
  }

  /** ARCore DEPTH16 image (little-endian mm) -> grayscale-16 PNG (big-endian mm), no filters. */
  private fun writeDepth16Png(shorts: ShortArray, w: Int, h: Int, out: File) {
    val raw = ByteArray((w.toLong() * h * 3 + h).toInt())  // filter byte + 2 bytes per px, per row
    var rp = 0
    for (yy in 0 until h) {
      raw[rp++] = 0  // filter none
      for (xx in 0 until w) {
        val mm = shorts[yy * w + xx].toInt() and 0xFFFF
        raw[rp++] = ((mm shr 8) and 0xFF).toByte()
        raw[rp++] = (mm and 0xFF).toByte()
      }
    }
    FileOutputStream(out).use { fos ->
      fos.write(PNG_SIG)
      val ihdr = ByteBuffer.allocate(13).order(ByteOrder.BIG_ENDIAN)
      ihdr.putInt(w); ihdr.putInt(h); ihdr.put(16); ihdr.put(0); ihdr.put(0); ihdr.put(0); ihdr.put(0)
      writeChunk(fos, "IHDR", ihdr.array())
      val deflated = ByteArrayOutputStream()
      DeflaterOutputStream(deflated, Deflater(6)).use { it.write(raw) }
      writeChunk(fos, "IDAT", deflated.toByteArray())
      writeChunk(fos, "IEND", ByteArray(0))
    }
  }

  /** GL preview + ARCore session pump. session.update() lives on the GL thread. */
  private inner class ARRenderer : GLSurfaceView.Renderer {
    @Volatile
    var latestFrame: Frame? = null

    @Volatile
    var paused = true

    private var oesTexture = 0
    private var program = 0
    private var aPos = 0
    private var aTex = 0
    private var viewportChanged = true
    private var vpW = 0
    private var vpH = 0

    private val staticVerts = floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)
    private val texCoords = FloatArray(8)

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
      GLES20.glClearColor(0f, 0f, 0f, 1f)
      val tex = IntArray(1)
      GLES20.glGenTextures(1, tex, 0)
      oesTexture = tex[0]
      GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
      GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
      GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
      GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
      GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
      val vs = compile(GLES20.GL_VERTEX_SHADER, VERTEX_SRC)
      val fs = compile(GLES20.GL_FRAGMENT_SHADER, FRAG_SRC)
      program = GLES20.glCreateProgram()
      GLES20.glAttachShader(program, vs)
      GLES20.glAttachShader(program, fs)
      GLES20.glLinkProgram(program)
      aPos = GLES20.glGetAttribLocation(program, "a_Position")
      aTex = GLES20.glGetAttribLocation(program, "a_TexCoord")
      session?.setCameraTextureName(oesTexture)
      viewportChanged = true
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
      GLES20.glViewport(0, 0, width, height)
      vpW = width; vpH = height
      viewportChanged = true
    }

    override fun onDrawFrame(gl: GL10?) {
      GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
      val s = session ?: return
      if (paused) return
      try {
        val f = s.update() ?: return
        latestFrame = f
        val cam = f.camera
        if (cam.trackingState != TrackingState.TRACKING) return
        if (viewportChanged) {
          viewportChanged = false
          try {
            f.transformCoordinates2d(
              Coordinates2d.OPENGL_NORMALIZED_DEVICE_COORDINATES, staticVerts,
              Coordinates2d.TEXTURE_NORMALIZED, texCoords
            )
          } catch (_: Throwable) {
            texCoords[0] = 0f; texCoords[1] = 0f; texCoords[2] = 1f; texCoords[3] = 0f
            texCoords[4] = 0f; texCoords[5] = 1f; texCoords[6] = 1f; texCoords[7] = 1f
          }
        }
        GLES20.glUseProgram(program)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
        GLES20.glUniform1i(GLES20.glGetUniformLocation(program, "sTexture"), 0)
        val vb = ByteBuffer.allocateDirect(8 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        vb.put(staticVerts).position(0)
        GLES20.glVertexAttribPointer(aPos, 2, GLES20.GL_FLOAT, false, 0, vb)
        GLES20.glEnableVertexAttribArray(aPos)
        val tb = ByteBuffer.allocateDirect(8 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        tb.put(texCoords).position(0)
        GLES20.glVertexAttribPointer(aTex, 2, GLES20.GL_FLOAT, false, 0, tb)
        GLES20.glEnableVertexAttribArray(aTex)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(aPos)
        GLES20.glDisableVertexAttribArray(aTex)
      } catch (_: CameraNotAvailableException) {
      } catch (_: Throwable) {
      }
    }

    private fun compile(type: Int, src: String): Int {
      val sh = GLES20.glCreateShader(type)
      GLES20.glShaderSource(sh, src)
      GLES20.glCompileShader(sh)
      return sh
    }
  }

  companion object {
    private val PNG_SIG = byteArrayOf(0x89.toByte(), 'P'.code.toByte(), 'N'.code.toByte(), 'G'.code.toByte(), 0x0D, 0x0A, 0x1A, 0x0A)

    private const val VERTEX_SRC = """
      attribute vec4 a_Position;
      attribute vec2 a_TexCoord;
      varying vec2 v_TexCoord;
      void main() {
        gl_Position = a_Position;
        v_TexCoord = a_TexCoord;
      }
    """

    private const val FRAG_SRC = """
      #extension GL_OES_EGL_image_external : require
      precision mediump float;
      uniform samplerExternalOES sTexture;
      varying vec2 v_TexCoord;
      void main() {
        gl_FragColor = texture2D(sTexture, v_TexCoord);
      }
    """

    private fun writeChunk(out: java.io.OutputStream, tag: String, data: ByteArray) {
      val len = ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN).putInt(data.size).array()
      val typeB = tag.toByteArray(Charsets.US_ASCII)
      val crc = CRC32()
      crc.update(typeB)
      crc.update(data)
      val csum = ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN).putInt(crc.value.toInt()).array()
      out.write(len); out.write(typeB); out.write(data); out.write(csum)
    }

    private fun zipDir(dir: File, out: File) {
      ZipOutputStream(java.io.BufferedOutputStream(FileOutputStream(out))).use { z ->
        z.setLevel(6)
        dir.walkTopDown().filter { it.isFile }.forEach { f ->
          val rel = f.relativeTo(dir).path.replace('\\', '/')
          z.putNextEntry(ZipEntry(rel))
          f.inputStream().use { it.copyTo(z) }
          z.closeEntry()
        }
      }
    }
  }
}
