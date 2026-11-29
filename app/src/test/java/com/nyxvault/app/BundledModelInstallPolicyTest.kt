package com.nyxvault.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class BundledModelInstallPolicyTest {
    @Test
    fun freshInstallCopiesBundledModel() {
        assertTrue(
            BundledModelInstallPolicy.shouldInstall(
                installedVersion = 0,
                appVersion = 9,
                modelExists = false,
                modelBytes = 0,
                tokenizerValid = false
            )
        )
    }

    @Test
    fun staleVersionMarkerDoesNotHideMissingModelFiles() {
        assertTrue(
            BundledModelInstallPolicy.shouldInstall(
                installedVersion = 9,
                appVersion = 9,
                modelExists = false,
                modelBytes = 0,
                tokenizerValid = false
            )
        )
    }

    @Test
    fun truncatedModelIsReinstalledEvenWhenVersionMarkerMatches() {
        assertTrue(
            BundledModelInstallPolicy.shouldInstall(
                installedVersion = 9,
                appVersion = 9,
                modelExists = true,
                modelBytes = 512,
                tokenizerValid = true
            )
        )
    }

    @Test
    fun invalidTokenizerForcesModelRepair() {
        assertTrue(
            BundledModelInstallPolicy.shouldInstall(
                installedVersion = 9,
                appVersion = 9,
                modelExists = true,
                modelBytes = 35_000_000,
                tokenizerValid = false
            )
        )
    }

    @Test
    fun validInstalledAssetsAreNotCopiedOnEveryLaunch() {
        assertFalse(
            BundledModelInstallPolicy.shouldInstall(
                installedVersion = 9,
                appVersion = 9,
                modelExists = true,
                modelBytes = 35_000_000,
                tokenizerValid = true
            )
        )
    }

    @Test
    fun appVersionUpgradeRefreshesTheBundledModel() {
        assertTrue(
            BundledModelInstallPolicy.shouldInstall(
                installedVersion = 8,
                appVersion = 9,
                modelExists = true,
                modelBytes = 35_000_000,
                tokenizerValid = true
            )
        )
    }
}
