package io.zoompilot.jetlink.hud

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import io.zoompilot.jetlink.BuildConfig
import io.zoompilot.jetlink.server.Native
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.TimeZone

/**
 * The comma's driving screen on the TURZX panel: the display snapshots the
 * comma sends over the link (HUD_SNAPSHOT), drawn by its own cluster
 * renderer ([ClusterNative]) into a landscape [Bitmap].
 *
 * Lives on the HUD's thread. The renderer starts with the first snapshot, so
 * a phone that never sees a comma with HUD support never loads it; if it
 * cannot start, [poll] stays false and the panel keeps the status screen.
 */
class ClusterScreen(private val context: Context, private val size: TurzxPacket.Size) : AutoCloseable {
    private var handle = 0L
    private var failed: String? = null
    private var version = 0L
    private var fedAt = Long.MIN_VALUE / 2
    private var errorLoggedAt = Long.MIN_VALUE / 2
    private var received = 0
    private var receivedAt = 0L
    private var lastError: String? = null

    // For the log: counts since the last summary, and the summary's time.
    private var fed = 0
    private var rendered = 0
    private var failures = 0
    /** Navigation media pieces taken (since the last summary, and in all). */
    private var navi = 0
    private var naviTotal = 0L
    private var renderNs = 0L
    private var summaryAt = SystemClock.elapsedRealtime()
    private var lastStatus: String? = null
    private val frame = ByteBuffer.allocateDirect(size.width * size.height * 4).order(ByteOrder.nativeOrder())

    /** Why the driving screen is not available, if it is not. */
    val unavailable: String? get() = failed

    /** Takes the newest snapshot, if one came; true while they keep coming. */
    fun poll(): Boolean {
        val now = SystemClock.elapsedRealtime()
        val bytes = Native.hudSnapshot(version, 0)
        if (bytes != null && bytes.size > VERSION_BYTES) {
            version = ByteBuffer.wrap(bytes, 0, VERSION_BYTES).order(ByteOrder.LITTLE_ENDIAN).long
            received += 1
            receivedAt = now
            if (received == 1) Log.i(TAG, "HUD first snapshot from the comma: ${bytes.size - VERSION_BYTES} bytes, version $version")
            if (open()) {
                val json = bytes.copyOfRange(VERSION_BYTES, bytes.size)
                if (ClusterNative.nativeFeed(handle, json, json.size)) {
                    fedAt = now
                    fed += 1
                } else {
                    failures += 1
                    lastError = "snapshot: ${ClusterNative.nativeError()}"
                    logError("HUD snapshot rejected: ${ClusterNative.nativeError()}")
                }
            }
        }
        if (handle != 0L) {
            val pieces = Native.hudNavi()
            if (pieces != null) {
                val taken = ClusterNative.nativeNavi(handle, pieces, pieces.size)
                if (taken < 0) {
                    failures += 1
                    lastError = "navi: ${ClusterNative.nativeError()}"
                    logError("HUD navigation media rejected: ${ClusterNative.nativeError()}")
                } else {
                    if (naviTotal == 0L && taken > 0) Log.i(TAG, "HUD first navigation media from the comma: $taken pieces, ${pieces.size} bytes")
                    navi += taken
                    naviTotal += taken
                }
            }
        }
        summarize(now)
        return handle != 0L && now - fedAt < FRESH_MS
    }

    /** Every [SUMMARY_MS] while snapshots come or the renderer is up: what the HUD did. */
    private fun summarize(now: Long) {
        if (now - summaryAt < SUMMARY_MS) return
        if (received > 0 || handle != 0L || failed != null) {
            val frameMs = if (rendered > 0) "%.1f".format(Locale.US, renderNs / 1e6 / rendered) else "-"
            val state = when {
                failed != null -> "failed: $failed"
                handle != 0L -> "open"
                else -> "not started"
            }
            Log.i(
                TAG,
                "HUD stats: snapshots $received total (last ${(now - receivedAt) / 1000} s ago), " +
                    "fed $fed, navi pieces $navi ($naviTotal total), frames $rendered ($frameMs ms), failures $failures, renderer $state" +
                    (lastError?.let { ", last error $it" } ?: ""),
            )
        }
        fed = 0
        navi = 0
        rendered = 0
        failures = 0
        renderNs = 0
        summaryAt = now
    }

    /** Draws the latest state into [target] (landscape, [size]). */
    fun render(target: Bitmap): Boolean {
        val offset = TimeZone.getDefault().getOffset(System.currentTimeMillis()) / 1000
        frame.clear()
        val started = System.nanoTime()
        if (!ClusterNative.nativeRender(handle, offset, frame)) {
            failures += 1
            lastError = "frame: ${ClusterNative.nativeError()}"
            logError("HUD cluster frame failed: ${ClusterNative.nativeError()}")
            return false
        }
        renderNs += System.nanoTime() - started
        rendered += 1
        frame.rewind()
        target.copyPixelsFromBuffer(frame)
        lastError = null
        return true
    }

    /**
     * One line for the status screen saying why the driving screen is not up,
     * so a photo of the panel tells it: no snapshots from the comma, the
     * renderer could not start, or a snapshot or frame failed.
     */
    fun status(connected: Boolean): String {
        val reason = failed?.let { "주행 화면 렌더러 실패: $it" }
            ?: lastError?.let { "주행 화면 오류: $it" }
            ?: when {
                received > 0 -> {
                    val ago = (SystemClock.elapsedRealtime() - receivedAt) / 1000
                    "HUD 데이터 ${received}개 받음 · 마지막 ${ago}초 전"
                }
                connected -> "코마가 HUD 데이터를 보내지 않음 (코마 carrot-rust-dev 필요)"
                else -> "코마 주행 데이터를 기다리는 중"
            }
        val line = "Jetlink ${BuildConfig.VERSION_NAME} · $reason"
        // Logged when the reason changes (not the seconds-ago count).
        val kind = reason.substringBefore(" · ")
        if (kind != lastStatus) {
            Log.i(TAG, "HUD status line: $line")
            lastStatus = kind
        }
        return if (line.length > STATUS_CHARS) line.take(STATUS_CHARS - 1) + "…" else line
    }

    override fun close() {
        if (handle != 0L) ClusterNative.nativeDestroy(handle)
        handle = 0L
    }

    /** Starts the renderer once; false if it could not, with the reason logged once. */
    private fun open(): Boolean {
        if (handle != 0L) return true
        if (failed != null) return false
        Log.i(TAG, "HUD cluster renderer starting ${size.width}x${size.height}")
        val reason = ClusterNative.loadError?.let { "libraries: $it" } ?: try {
            val extracting = SystemClock.elapsedRealtime()
            val root = assets()
            Log.i(TAG, "HUD assets ready in ${SystemClock.elapsedRealtime() - extracting} ms: ${root.path}")
            val params = File(context.filesDir, "carrot-hud/params")
            val started = SystemClock.elapsedRealtime()
            handle = ClusterNative.nativeCreate(root.path, params.path, size.width, size.height)
            if (handle != 0L) {
                Log.i(TAG, "HUD cluster renderer started ${size.width}x${size.height} in ${SystemClock.elapsedRealtime() - started} ms")
                null
            } else {
                ClusterNative.nativeError()
            }
        } catch (error: IOException) {
            "assets: ${error.message}"
        }
        if (reason != null) {
            failed = reason
            Log.w(TAG, "HUD cluster renderer unavailable, keeping the status screen: $reason")
        }
        return handle != 0L
    }

    /** The renderer's asset tree, copied out of the APK once per app version. */
    private fun assets(): File {
        val root = File(context.filesDir, "carrot-hud/root")
        val stamp = File(root, ".version")
        val want = BuildConfig.VERSION_CODE.toString()
        if (stamp.isFile && stamp.readText() == want) return root
        root.deleteRecursively()
        copy("cluster", root)
        stamp.writeText(want)
        val files = root.walkTopDown().filter { it.isFile }.toList()
        Log.i(TAG, "HUD assets copied: ${files.size} files, ${files.sumOf { it.length() } / 1024} KB")
        return root
    }

    private fun copy(path: String, into: File) {
        val children = context.assets.list(path).orEmpty()
        if (children.isEmpty()) {
            into.parentFile?.mkdirs()
            context.assets.open(path).use { input -> into.outputStream().use { input.copyTo(it) } }
            return
        }
        into.mkdirs()
        for (child in children) copy("$path/$child", File(into, child))
    }

    private fun logError(message: String) {
        val now = SystemClock.elapsedRealtime()
        if (now - errorLoggedAt >= ERROR_LOG_MS) {
            Log.w(TAG, message)
            errorLoggedAt = now
        }
    }

    companion object {
        private const val TAG = "jetlink"
        private const val VERSION_BYTES = 8
        /** The comma sends one each inference window (20 Hz); this long without one, the status screen. */
        private const val FRESH_MS = 1500L
        private const val ERROR_LOG_MS = 10_000L
        private const val STATUS_CHARS = 90
        private const val SUMMARY_MS = 10_000L
    }
}
