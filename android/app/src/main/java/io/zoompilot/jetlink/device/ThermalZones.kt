package io.zoompilot.jetlink.device

import java.io.File

/** The chip's temperatures, °C: the hottest sensor of each part, null for one the phone does not show. */
data class ChipTemps(val cpu: Float? = null, val gpu: Float? = null, val npu: Float? = null) {
    val hottest: Float? get() = listOfNotNull(cpu, gpu, npu).maxOrNull()

    /** Whole degrees, as the tile shows them. */
    fun rounded(): ChipTemps {
        fun whole(t: Float?) = t?.let { Math.round(it).toFloat() }
        return ChipTemps(whole(cpu), whole(gpu), whole(npu))
    }
}

/**
 * The kernel's thermal zones. Android has no call for a chip's temperature
 * (PowerManager gives a status and a headroom, the battery its own sensor),
 * and whether an app may read these files is the maker's choice: some phones
 * allow it, some refuse. [read] is null where they refuse, after one look.
 */
class ThermalZones(private val root: File = File("/sys/class/thermal")) {
    enum class Part { Cpu, Gpu, Npu }

    private class Zone(val part: Part, val type: String, val temp: File)

    private var zones: List<Zone>? = null
    private var last: ChipTemps? = null

    /** What the first look found, for the log. */
    var summary: String = "not read yet"
        private set

    /** The temperatures now, evened out over a few reads; null when the phone shows none. */
    @Synchronized
    fun read(): ChipTemps? {
        val known = zones ?: find().also { zones = it }
        if (known.isEmpty()) return null
        val now = known.mapNotNull { zone -> celsius(zone.temp)?.let { zone.part to it } }
            .groupBy({ it.first }, { it.second }).mapValues { it.value.max() }
        val before = last
        val temps = ChipTemps(
            cpu = smooth(before?.cpu, now[Part.Cpu]),
            gpu = smooth(before?.gpu, now[Part.Gpu]),
            npu = smooth(before?.npu, now[Part.Npu]),
        )
        last = temps
        return temps.takeIf { it.hottest != null }
    }

    private fun find(): List<Zone> {
        // The folder's listing can be refused where its files are not.
        val listed = root.list()?.filter { it.startsWith(ZONE) }
        val names = when {
            !listed.isNullOrEmpty() -> listed
            (0 until PROBE).any { type("$ZONE$it") != null } -> (0 until MOST).map { "$ZONE$it" }
            else -> emptyList()
        }
        val types = names.mapNotNull { name -> type(name)?.let { name to it } }
        val zones = types.mapNotNull { (name, type) -> part(type)?.let { Zone(it, type, File(root, "$name/temp")) } }
        val readable = zones.filter { celsius(it.temp) != null }
        summary = if (readable.isEmpty()) {
            "not available to apps on this device (${names.size} zones, ${types.size} with a readable type, ${zones.size} of the chip)"
        } else {
            readable.groupBy { it.part }.entries.joinToString("; ", "${readable.size} of ${types.size} zones: ") { (part, of) ->
                "$part ${of.joinToString(",") { it.type }}"
            }
        }
        return readable
    }

    private fun type(name: String): String? = text(File(root, "$name/type"))?.takeIf(String::isNotEmpty)

    companion object {
        private const val ZONE = "thermal_zone"
        private const val PROBE = 10
        private const val MOST = 200

        /** How much of a new reading shows at once: a core's sensor jumps 10 °C in a second. */
        private const val WEIGHT = 0.4f

        private val NOT_SENSOR = Regex("(^|[^a-z])(trip|limit|limits|thresh|crit|bcl|alarm|mitig)")
        private val NPU = Regex("(^|[^a-z])(npu|nsp|cdsp|tpu|apu|mdla|q6-hvx|compute-hvx)|^mtkts(vpu|mdla|apu)")
        private val GPU = Regex("(^|[^a-z])gpu|^mtktsgpu|^g3d$")
        private val CPU = Regex("(^|[^a-z])cpu|^mtktscpu|^(big|mid|little)$")

        /** The part a zone's type names, as Qualcomm, MediaTek, Samsung and Google spell them; null for the rest. */
        fun part(type: String): Part? {
            val name = type.lowercase()
            if (NOT_SENSOR.containsMatchIn(name)) return null
            return when {
                NPU.containsMatchIn(name) -> Part.Npu
                GPU.containsMatchIn(name) -> Part.Gpu
                CPU.containsMatchIn(name) -> Part.Cpu
                else -> null
            }
        }

        /** A zone's number in °C: thousandths on nearly every phone, whole degrees on a few. Null for a sensor that is off. */
        fun celsius(raw: Long): Float? = (if (raw >= 1000) raw / 1000f else raw.toFloat()).takeIf { it in 5f..130f }

        private fun celsius(file: File): Float? = text(file)?.toLongOrNull()?.let(::celsius)

        private fun text(file: File): String? = runCatching { file.readText().trim() }.getOrNull()

        private fun smooth(before: Float?, now: Float?): Float? =
            if (before == null || now == null) now else before + (now - before) * WEIGHT
    }
}
