package com.nyxvault.app

/**
 * Decides whether bundled model assets must be restored from the APK.
 * A saved version marker alone is never proof that the private files still exist.
 */
internal object BundledModelInstallPolicy {
    const val MIN_MODEL_BYTES = 1_000_000L
    const val MIN_TOKENIZER_BYTES = 1_000L

    fun shouldInstall(
        installedVersion: Int,
        appVersion: Int,
        modelExists: Boolean,
        modelBytes: Long,
        tokenizerValid: Boolean
    ): Boolean {
        return installedVersion < appVersion ||
            !modelExists ||
            modelBytes < MIN_MODEL_BYTES ||
            !tokenizerValid
    }
}
