package io.zoompilot.jetlink.server

/**
 * libjetlink.so: the jetlink server in Swift, the same code the iPhone and
 * Mac apps run (JetlinkKit/Sources/JetlinkAndroid/Bridge.swift). Strings in
 * and out, JSON where there is structure. The calls that wait (command,
 * snapshot, logs) belong on a background thread.
 */
object Native {
    init {
        System.loadLibrary("jetlink")
    }

    /** Starts the server; null, or why it could not start. */
    external fun start(config: String): String?

    /** Stops the server and releases the engine. */
    external fun stop()

    /** One control command, `{"cmd": "prepare", ...}`; returns its reply. Blocks. */
    external fun command(command: String): String

    /** The app's state once its version passes [after], or after [timeoutMs]; empty when nothing changed. Blocks. */
    external fun snapshot(after: Long, timeoutMs: Int): String

    /** Log lines numbered after [after]: `{"next": n, "lines": [...]}`. */
    external fun logs(after: Long): String

    /**
     * The comma's gadget, opened with its vendor interface claimed: the
     * connection's file descriptor and the bulk endpoints' addresses. Null
     * or an error.
     */
    external fun usbAttach(fd: Int, inEndpoint: Int, outEndpoint: Int): String?

    /** The gadget is going; returns once nothing uses the descriptor. */
    external fun usbDetach()

    /** "nominal", "fair", "serious" or "critical", for the benchmark's reports. */
    external fun reportThermal(label: String)

    /**
     * The newest cluster HUD snapshot past version [after], or null after
     * [timeoutMs]: an 8-byte little-endian version, then the snapshot JSON.
     * Blocks.
     */
    external fun hudSnapshot(after: Long, timeoutMs: Int): ByteArray?

    /**
     * Navigation media pieces (the comma's 0x4001) held for the HUD renderer,
     * each as a little-endian u32 length and the piece; null when none. Does not block.
     */
    external fun hudNavi(): ByteArray?

    /** The TURZX panel drew a driving frame (true) or stopped (false); the comma reads it as carrot_hud_connected. */
    external fun hudPanel(drawing: Boolean)

    /** The onnxruntime version, for Settings before the server has said it. */
    external fun runtimeVersion(): String
}
