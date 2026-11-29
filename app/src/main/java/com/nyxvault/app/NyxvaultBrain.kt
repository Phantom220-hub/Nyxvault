package com.nyxvault.app

import java.io.Closeable
import java.io.File

/**
 * The one NYXVAULT brain. Every user question is answered by the trained
 * Transformer. Local notes may ground a response, but are never returned verbatim.
 */
class NyxvaultBrain : Closeable {
    private var transformer: OnnxTransformer? = null
    val hasTransformer: Boolean get() = transformer != null

    fun loadTransformer(modelFile: File, tokenizerFile: File): Boolean {
        val loaded = OnnxTransformer(modelFile, tokenizerFile)
        transformer?.close()
        transformer = loaded
        return true
    }

    fun generateReply(question: String, conversationContext: String = ""): String? =
        generate(question, conversationContext, emptyList())

    fun answer(question: String, examples: List<Example>, conversationContext: String = ""): String {
        if (transformer == null) {
            return "Локальная модель NYXVAULT не загружена. Импортируй актуальную модель, чтобы я мог генерировать ответы."
        }
        return generate(question, conversationContext, examples)
            ?: "Модель не смогла сформировать связный ответ. Попробуй переформулировать сообщение."
    }

    private fun generate(
        question: String,
        conversationContext: String,
        examples: List<Example>
    ): String? {
        val model = transformer ?: return null
        val reference = referenceContext(question, examples)
        val fullContext = listOf(conversationContext, reference)
            .filter { it.isNotBlank() }
            .joinToString("\n\n")
        val prompt = ProgrammingPrompt.build(question, fullContext)
        val dialogue = prompt.contains("### Task type: dialogue\n")
        val maxTokens = if (dialogue) 128 else 384

        return try {
            model.generate(
                prompt,
                maxNewTokens = maxTokens,
                temperature = 0.7f,
                repetitionPenalty = 1.12f
            ).trim().takeIf { it.isNotBlank() }
        } catch (_: Exception) {
            null
        }
    }

    /**
     * Retrieve one relevant note as evidence for the model.
     * The answer itself must always be composed by the Transformer.
     */
    private fun referenceContext(question: String, examples: List<Example>): String {
        if (examples.isEmpty()) return ""
        val match = IntelligenceEngine.rank(question, examples.map { it.question }) ?: return ""
        if (match.score < 0.16) return ""
        val example = examples.getOrNull(match.index) ?: return ""
        return buildString {
            append("СПРАВОЧНАЯ ЗАПИСЬ ДЛЯ ОТВЕТА (не копируй её дословно):\n")
            append("Тема: ").append(example.question).append("\n")
            append("Факты: ").append(example.answer).append("\n")
            append("Сформулируй самостоятельный ответ на исходный вопрос с учётом этого материала.")
        }
    }

    override fun close() {
        transformer?.close()
        transformer = null
    }
}
