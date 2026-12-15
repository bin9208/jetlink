package io.zoompilot.jetlink.device

import io.zoompilot.jetlink.device.ThermalZones.Part
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

/** The chip's sensors found by their names, and read in °C. */
class ThermalZonesTest {
    @get:Rule val folder = TemporaryFolder()

    private fun zone(index: Int, type: String, temp: String): File {
        val dir = File(folder.root, "thermal_zone$index").apply { mkdirs() }
        File(dir, "type").writeText("$type\n")
        return File(dir, "temp").apply { writeText("$temp\n") }
    }

    @Test
    fun theMakersNamesForEachPart() {
        for (name in listOf("cpu-1-0", "cpuss-0", "cpu-0-0-usr", "cpullc-0-0", "mtktscpu", "cpu-big-core0-1", "BIG", "LITTLE")) {
            assertEquals(name, Part.Cpu, ThermalZones.part(name))
        }
        for (name in listOf("gpuss-0", "gpuss-max-step", "gpu0", "mtktsgpu", "G3D")) assertEquals(name, Part.Gpu, ThermalZones.part(name))
        for (name in listOf("nsphvx-0", "nsphmx-1", "nspss-0", "npu-usr", "NPU", "TPU", "apu", "mtktsvpu", "q6-hvx-usr")) {
            assertEquals(name, Part.Npu, ThermalZones.part(name))
        }
        // "soc" is the battery's charge on a Snapdragon, not a temperature;
        // "*-hw-trip-*" on SM8850/SM8850P reports a fixed 105 °C hardware trip threshold.
        for (name in listOf(
            "battery", "soc", "input-therm", "xo-therm", "pm8550_tz", "mdmss-0", "ddr", "camera-0",
            "cpu-hw-trip-0", "cpu-hw-trip-1", "gpu-hw-trip-0", "cpu-0-crit", "limits-cpu-0",
        )) {
            assertNull(name, ThermalZones.part(name))
        }
    }

    @Test
    fun numbersAreThousandthsOrWholeDegreesAndAnOffSensorIsNone() {
        assertEquals(61.2f, ThermalZones.celsius(61200)!!, 0.01f)
        assertEquals(61f, ThermalZones.celsius(61)!!, 0.01f)
        for (off in listOf(0L, -40000L, -273000L, 200000L)) assertNull(ThermalZones.celsius(off))
    }

    @Test
    fun theHottestOfEachPartEvenedOut() {
        val hot = zone(0, "cpu-0-0", "60000")
        zone(1, "cpu-1-0", "50000")
        zone(2, "nsphvx-0", "48000")
        zone(3, "gpuss-0", "-40000")
        zone(4, "battery", "99000")
        val zones = ThermalZones(folder.root)
        assertEquals(ChipTemps(cpu = 60f, npu = 48f), zones.read())
        assertTrue(zones.summary, zones.summary.startsWith("3 of 5 zones") && "Npu nsphvx-0" in zones.summary)
        hot.writeText("70000\n")
        assertEquals(64f, zones.read()!!.cpu!!, 0.01f)
        assertEquals(ChipTemps(cpu = 68f, npu = 48f), zones.read()!!.let { zones.read()!! }.rounded())
    }

    @Test
    fun aPhoneThatShowsNoneIsAskedOnce() {
        val zones = ThermalZones(File(folder.root, "absent"))
        assertNull(zones.read())
        assertTrue(zones.summary.startsWith("not available"))
        File(folder.root, "absent").mkdirs()
        assertNull(zones.read())
    }
}
