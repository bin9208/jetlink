package io.zoompilot.jetlink.settings

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Which NPU experiments each app offers, and the default on an 8 Elite (the main app carrot.54, the test app carrot.87). */
class ExperimentsTest {
    @Test
    fun theMainAppOffersTheHot192GuardOnAnEightEliteAlone() {
        assertEquals(listOf(MAIN_APP_EXPERIMENT), offeredExperiments(testApp = false, hexagon = 79).map { it.first })
        assertTrue(offeredExperiments(testApp = false, hexagon = 73).isEmpty())
        assertTrue(offeredExperiments(testApp = false, hexagon = null).isEmpty())
    }

    @Test
    fun theTestAppKeepsItsSweepList() {
        val v79 = offeredExperiments(testApp = true, hexagon = 79).map { it.first }
        assertTrue(MAIN_APP_EXPERIMENT in v79 && "norm-guard-224" in v79 && "fold-vision-prescale" in v79)
        // no norm guard on a v73: every one made N16 far worse on a Tab S9 Ultra
        assertTrue(offeredExperiments(testApp = true, hexagon = 73).none { it.first.startsWith("norm-guard") })
    }

    @Test
    fun eachAppTurnsTheGuardOnOnceOnAnEightElite() {
        assertEquals(setOf(MAIN_APP_EXPERIMENT), Settings.migratedExperiments(null, from = 1, stable = true, hexagon = 79))
        assertEquals(setOf("x", MAIN_APP_EXPERIMENT), Settings.migratedExperiments(setOf("x"), from = 2, stable = true, hexagon = 79))
        // the main app had its turn in carrot.54: off since then is the owner's choice
        assertNull(Settings.migratedExperiments(emptySet(), from = 3, stable = true, hexagon = 79))
        assertEquals(setOf(MAIN_APP_EXPERIMENT), Settings.migratedExperiments(emptySet(), from = 3, stable = false, hexagon = 79))
        assertNull(Settings.migratedExperiments(null, from = 1, stable = true, hexagon = 73))
        assertNull(Settings.migratedExperiments(null, from = 1, stable = false, hexagon = 73))
        assertNull(Settings.migratedExperiments(null, from = 1, stable = false, hexagon = null))
    }
}
