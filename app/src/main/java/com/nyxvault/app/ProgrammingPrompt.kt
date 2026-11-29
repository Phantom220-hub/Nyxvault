package com.nyxvault.app

import java.util.Locale

/**
 * Formats coding requests exactly like the structured records produced by
 * training/data_schema.py. The app and the training pipeline share one prompt shape.
 */
object ProgrammingPrompt {
    fun build(question: String, conversationContext: String = ""): String {
        val text = question.lowercase(Locale.ROOT)
        val projectRequest = listOf(
            "создай игру", "создать игру", "сделай игру", "сделать игру", "собери игру", "создай настоящую игру",
            "создай проект", "создать проект", "полный проект", "напиши игру",
            "make a game", "create a game", "build a project", "full project"
        ).any { text.contains(it) }
        val asksToCreate = listOf("напиши ", "создай ", "сделай ", "реализуй ").any {
            text.contains(it)
        }
        val programArtifact = listOf(
            "код", "программу", "скрипт", "функцию", "класс", "алгоритм",
            "калькулятор", "html", "кнопку", "сайт", "страницу", "форму",
            "приложение", "игру", "бота"
        ).any { text.contains(it) }
        val explicitCodingIntent = listOf(
            "напиши код", "покажи код", "пример кода", "напиши программу",
            "создай программу", "сделай программу", "напиши скрипт", "создай скрипт",
            "напиши функцию", "реализуй функцию", "создай класс", "реализуй класс",
            "напиши алгоритм", "реализуй алгоритм", "напиши калькулятор",
            "сделай калькулятор", "исправь ошибку", "найди ошибку", "отладь код"
        ).any { text.contains(it) } || (asksToCreate && programArtifact)
        val ordinaryConversation = !projectRequest && !explicitCodingIntent

        val detectedLanguage = when {
            text.contains("godot") || text.contains("gdscript") -> "gdscript"
            text.contains("kotlin") || text.contains("android") -> "kotlin"
            text.contains("typescript") -> "typescript"
            text.contains("javascript") || text.contains("html") ||
                text.contains("css") || text.contains("браузер") -> "javascript"
            text.contains("c++") -> "cpp"
            text.contains("rust") -> "rust"
            text.contains("python") || text.contains("питон") -> "python"
            else -> "python"
        }
        // Natural-language answers are generated in Russian; programming-language
        // labels are reserved for code-generation requests.
        val language = if (ordinaryConversation) "ru" else detectedLanguage

        val level: Int
        val topic: String
        val taskType: String

        if (projectRequest) {
            level = 8
            topic = if (language == "gdscript" || language == "javascript") {
                "complete-programs"
            } else {
                "multi-file-projects"
            }
            taskType = "design"
        } else {
            if (ordinaryConversation) {
                topic = when {
                    text.contains("перем") || text.contains("тип int") ||
                        text.contains("тип str") || text.contains(" int ") ||
                        text.contains(" str ") -> "variables-and-types"
                    text.contains("цикл") || text.contains(" for ") ||
                        text.contains(" while ") -> "loops"
                    text.contains("функци") -> "functions-basics"
                    text.contains("спис") || text.contains("list") -> "lists-and-indexing"
                    text.contains("словар") || text.contains("dict") -> "dicts-and-sets"
                    text.contains("ошиб") -> "reading-error-messages"
                    else -> "general-conversation"
                }
                level = if (topic == "dicts-and-sets") 2 else 1
                val asksForExplanation = listOf(
                    "объясни", "объясните", "поясни", "что такое", "что значит", "что означает", "почему", "чем ",
                    "расскажи о", "расскажите о", "расскажи про", "расскажите про",
                    "для чего", "зачем", "как работает", "как сделать", "как начать",
                    "как выбрать", "как устроен", "в чем разница", "в чём разница"
                ).any { text.contains(it) }
                taskType = if (topic != "general-conversation" || asksForExplanation) "explain" else "dialogue"
            } else when (language) {
                "gdscript" -> {
                    level = 7
                    topic = "godot-gdscript"
                    taskType = "write_code"
                }
                "kotlin" -> {
                    level = 7
                    topic = "android-kotlin"
                    taskType = "design"
                }
                "javascript", "typescript" -> {
                    level = 6
                    topic = "concurrency-and-async"
                    taskType = "write_code"
                }
                else -> {
                    level = 1
                    topic = "functions-basics"
                    taskType = "write_code"
                }
            }
        }

        val task = buildString {
            if (conversationContext.isNotBlank()) {
                append("Предыдущий контекст:\n")
                append(conversationContext.takeLast(1000))
                append("\n\n")
            }
            append(question.trim())
        }

        return buildString {
            append("### Level: ").append(level).append("\n")
            append("### Topic: ").append(topic).append("\n")
            append("### Task type: ").append(taskType).append("\n")
            append("### Language: ").append(language).append("\n")
            append("### Task\n").append(task).append("\n")
            append("### Solution\n")
        }
    }
}
