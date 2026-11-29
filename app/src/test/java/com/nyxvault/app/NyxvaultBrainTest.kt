package com.nyxvault.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class NyxvaultBrainTest {
    private val brain = NyxvaultBrain()

    @Test
    fun missingModelDoesNotReturnStoredAnswerVerbatim() {
        val knowledge = listOf(
            Example("Что такое Python?", "Python — язык программирования общего назначения.")
        )
        val answer = brain.answer("Что такое Python?", knowledge)
        assertTrue(answer.contains("модель", ignoreCase = true))
        assertFalse(answer.contains("язык программирования общего назначения"))
    }

    @Test
    fun missingModelDoesNotReturnPresetLesson() {
        val answer = brain.answer("Урок по Python: циклы", emptyList())
        assertTrue(answer.contains("модель", ignoreCase = true))
        assertFalse(answer.contains("for number"))
    }

    @Test
    fun exampleDataRemainsSimpleAndShared() {
        val item = Example("question", "answer")
        assertEquals("question", item.question)
        assertEquals("answer", item.answer)
    }
}
