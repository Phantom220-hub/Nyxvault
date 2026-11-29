package com.nyxvault.app

import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AcademyEngineTest {
    @Test
    fun ordinaryExplanationDoesNotOpenTheCannedLessonMenu() {
        assertNull(AcademyEngine.respond("Объясни, почему ты иногда отвечаешь не по теме."))
    }

    @Test
    fun ordinaryGreetingDoesNotOpenTheCannedLessonMenu() {
        assertNull(AcademyEngine.respond("Привет, как дела?"))
    }

    @Test
    fun explicitPythonLoopLessonSelectsLoopsInsteadOfGenericPythonLesson() {
        val answer = AcademyEngine.respond("Урок по Python: циклы") ?: error("Expected a lesson")
        assertTrue(answer.contains("Python: циклы"))
        assertTrue(answer.contains("for number"))
    }

    @Test
    fun explicitPythonLoopQuizSelectsTheRequestedTopic() {
        val answer = AcademyEngine.respond("Тест по Python: циклы") ?: error("Expected a quiz")
        assertTrue(answer.contains("ПРАКТИКА"))
        assertTrue(answer.contains("for"))
    }
}
