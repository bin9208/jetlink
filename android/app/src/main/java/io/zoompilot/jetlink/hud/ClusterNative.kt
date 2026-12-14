package io.zoompilot.jetlink.hud

import java.nio.ByteBuffer

/**
 * libcarrot_hud.so: the comma's cluster renderer built for Android
 * (vendor/carrot-hud). Every call for one handle comes from the thread that
 * created it: the renderer's EGL context is current there.
 */
object ClusterNative {
    /** Null once the libraries loaded; otherwise why they did not. */
    val loadError: String? = try {
        // The renderer opens raylib by name, so it has to be loaded first.
        System.loadLibrary("c++_shared")
        System.loadLibrary("openpilot-raylib")
        System.loadLibrary("carrot_hud")
        null
    } catch (error: UnsatisfiedLinkError) {
        error.message ?: "UnsatisfiedLinkError"
    }

    /** A renderer for a [width] x [height] landscape frame; 0 on failure ([nativeError]). */
    @JvmStatic external fun nativeCreate(root: String, paramsDir: String, width: Int, height: Int): Long

    /** One HUD snapshot (the comma's 0x4000 payload); false on a bad one. */
    @JvmStatic external fun nativeFeed(handle: Long, snapshot: ByteArray, length: Int): Boolean

    /** Navigation media pieces ([Native.hudNavi]'s bytes); the number taken, or -1 ([nativeError]). */
    @JvmStatic external fun nativeNavi(handle: Long, pieces: ByteArray, length: Int): Int

    /** Draws a frame as RGBA into [frame] (direct, width*height*4 bytes). */
    @JvmStatic external fun nativeRender(handle: Long, utcOffsetSeconds: Int, frame: ByteBuffer): Boolean

    /** The last failure on this thread. */
    @JvmStatic external fun nativeError(): String

    @JvmStatic external fun nativeDestroy(handle: Long)
}
