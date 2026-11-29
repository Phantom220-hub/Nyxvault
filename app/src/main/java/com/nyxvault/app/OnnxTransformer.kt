package com.nyxvault.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.Closeable
import java.io.File
import java.nio.LongBuffer
import kotlin.random.Random

/**
 * Runs the single NYXVAULT Transformer exported by training/export_mobile.py.
 * The model is optional until a real checkpoint has been trained and imported.
 */
class OnnxTransformer(
    modelFile: File,
    tokenizerFile: File,
    private val blockSize: Int = 512
) : Closeable {
    private val environment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val tokenizer: ByteLevelBpeTokenizer

    init {
        require(modelFile.isFile && modelFile.length() > 0L) { "ONNX model file is missing or empty" }
        require(tokenizerFile.isFile && tokenizerFile.length() > 0L) { "Tokenizer file is missing or empty" }
        tokenizer = ByteLevelBpeTokenizer(tokenizerFile.readText(Charsets.UTF_8))
        session = environment.createSession(modelFile.absolutePath, OrtSession.SessionOptions())
    }

    fun generate(prompt: String, maxNewTokens: Int = 384, temperature: Float = 0.7f, repetitionPenalty: Float = 1.12f): String {
        val ids = tokenizer.encode(prompt).takeLast(blockSize).toMutableList()
        if (ids.isEmpty()) return ""
        val generated = ArrayList<Int>()
        val random = Random.Default

        repeat(maxNewTokens.coerceIn(1, 512)) {
            val context = ids.takeLast(blockSize).map(Int::toLong).toLongArray()
            val input = OnnxTensor.createTensor(
                environment,
                LongBuffer.wrap(context),
                longArrayOf(1L, context.size.toLong())
            )
            val nextId = try {
                session.run(mapOf("input_ids" to input)).use { result ->
                    val batch = result[0].value as Array<Array<FloatArray>>
                    val logits = batch[0].last()
                    sample(logits, temperature, repetitionPenalty, generated, random)
                }
            } finally {
                input.close()
            }
            if (nextId == tokenizer.endTokenId()) return tokenizer.decode(generated)
            ids.add(nextId)
            generated.add(nextId)
            if (ids.size > blockSize) ids.removeAt(0)
        }
        return tokenizer.decode(generated)
    }

    private fun sample(
        logits: FloatArray,
        temperature: Float,
        repetitionPenalty: Float,
        generated: List<Int>,
        random: Random
    ): Int {
        val adjusted = logits.copyOf()
        val penalty = repetitionPenalty.coerceIn(1.0f, 1.5f)
        // Penalize recently generated token IDs, not the prompt itself.
        generated.takeLast(64).toSet().forEach { tokenId ->
            if (tokenId in adjusted.indices) {
                val value = adjusted[tokenId]
                adjusted[tokenId] = if (value >= 0f) value / penalty else value * penalty
            }
        }
        val topK = 20.coerceAtMost(adjusted.size)
        val candidates = adjusted.indices.sortedByDescending { adjusted[it] }.take(topK)
        val scale = temperature.coerceIn(0.15f, 1.5f)
        val maxLogit = candidates.maxOf { adjusted[it] / scale }
        val weights = candidates.map { kotlin.math.exp((adjusted[it] / scale - maxLogit).toDouble()) }
        val total = weights.sum()
        var choice = random.nextDouble() * total
        for (i in candidates.indices) {
            choice -= weights[i]
            if (choice <= 0.0) return candidates[i]
        }
        return candidates.last()
    }

    override fun close() {
        session.close()
    }
}
