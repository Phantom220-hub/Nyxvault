package com.nyxvault.app

import java.io.Closeable
import java.io.File

/**
 * The one NYXVAULT brain. Retrieval, reasoning, math tools and the optional
 * trained Transformer are coordinated here instead of behaving as separate AIs.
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

    fun academyResponse(question: String, teacherMode: Boolean = false): String? =
        AcademyEngine.respond(question, teacherMode)

    fun generateReply(question: String, conversationContext: String = ""): String? {
        val model = transformer ?: return null
        val generated = try {
            model.generate(ProgrammingPrompt.build(question, conversationContext), maxNewTokens = 128, temperature = 0.7f, repetitionPenalty = 1.12f).trim()
        } catch (_: Exception) {
            ""
        }
        return generated.takeIf { it.isNotBlank() }
    }

    fun answer(question: String, examples: List<Example>, conversationContext: String = ""): String {
        LinearEquationSolver.solve(question)?.let { return it }
        MathSolver.solve(question)?.let { return it }

        val prompt = ProgrammingPrompt.build(question, conversationContext)
        val isDialogue = prompt.contains("### Task type: dialogue\n")
        val model = transformer
        if (model != null) {
            val generated = try {
                (
                    if (isDialogue) model.generate(
                        prompt, maxNewTokens = 128, temperature = 0.7f, repetitionPenalty = 1.12f
                    ) else model.generate(
                        prompt, maxNewTokens = 384, temperature = 0.7f, repetitionPenalty = 1.12f
                    )
                ).trim()
            } catch (_: Exception) {
                ""
            }
            if (generated.isNotBlank()) return generated
            if (isDialogue) {
                return "Я пока не смог сформулировать связный ответ. Попробуй сказать это другими словами."
            }
        } else if (isDialogue) {
            return "Локальная модель NYXVAULT ещё не загружена, поэтому я не могу сгенерировать ответ."
        }

        // Retrieval is a fallback for technical questions only. Natural conversation
        // is handled by the Transformer rather than copied from a memorized FAQ row.
        KnowledgeReasoner.answer(question, examples)?.let { return it }
        val ranked = IntelligenceEngine.rank(question, examples.map { it.question })
        if (ranked != null && ranked.score >= 0.16) {
            val answer = examples[ranked.index].answer
            val framing = IntelligenceEngine.formatKnowledgeAnswer(question, answer, ranked.score)
            val caution = IntelligenceEngine.uncertainty(ranked.score)
            return if (caution.isBlank()) framing else "$framing\n\n$caution"
        }

        return "Я пока не нашёл достаточно надёжного ответа в локальной базе. Добавь проверенное объяснение через Teacher Mode."
    }

    override fun close() {
        transformer?.close()
        transformer = null
    }
}
