package com.nyxvault.app

import android.app.Activity
import android.app.AlertDialog
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.content.Intent
import android.content.pm.PackageManager
import android.speech.RecognizerIntent
import android.speech.tts.TextToSpeech
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.security.SecureRandom
import javax.crypto.SecretKeyFactory
import javax.crypto.spec.PBEKeySpec
import android.util.Base64
import kotlin.math.ln
import kotlin.math.sqrt

class MainActivity : Activity() {
    private val bg = Color.rgb(7, 12, 24)
    private val panel = Color.rgb(17, 27, 46)
    private val accent = Color.rgb(65, 143, 224)
    private val textColor = Color.rgb(232, 240, 255)
    private val muted = Color.rgb(150, 169, 198)
    private lateinit var messages: LinearLayout
    private lateinit var scroll: ScrollView
    private lateinit var input: EditText
    private lateinit var status: TextView
    private lateinit var knowledgeFile: File
    private var examples = mutableListOf<Example>()
    private var teacherUnlocked = false
    private var webEnabled = false
    private var busy = false
    private lateinit var webButton: Button
    private lateinit var memoryStore: MemoryStore
    private lateinit var conversationMemory: ConversationMemory
    private lateinit var voiceButton: Button
    private lateinit var modeButton: Button
    private var currentMode = "Обычный"
    private var voiceOutput = false
    private var pendingSpeechLanguage = "ru-RU"
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private val speechRequestCode = 7042
    private val audioPermissionCode = 7043
    private val modelFileRequestCode = 7044
    private val tokenizerFileRequestCode = 7045
    private lateinit var brain: NyxvaultBrain
    private lateinit var modelButton: Button
    private var modelLoadError: String? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = bg
        window.navigationBarColor = bg
        knowledgeFile = File(filesDir, "knowledge.jsonl")
        brain = NyxvaultBrain()
        try {
            installBundledModel()
        } catch (error: Exception) {
            modelLoadError = generateSequence(error as Throwable?) { it.cause }
                .take(5)
                .joinToString("\\n") {
                    "${it.javaClass.simpleName}: ${it.message ?: "без текста ошибки"}"
                }
            android.util.Log.e("NYXVAULT", "Bundled model installation failed", error)
        }
        reloadTransformer(notify = false)
        memoryStore = MemoryStore(this)
        conversationMemory = ConversationMemory(this)
        tts = TextToSpeech(this) { result ->
            ttsReady = result == TextToSpeech.SUCCESS
            if (ttsReady) tts?.language = Locale("ru", "RU")
        }
        loadKnowledge()
        buildInterface()
        addMessage("Привет! Я NYXVAULT. После загрузки модели я буду самостоятельно формировать ответы на твои сообщения.", false)
        updateStatus()
    }

    private fun buildInterface() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18), dp(20), dp(18), dp(12))
            setBackgroundColor(bg)
        }
        root.addView(TextView(this).apply {
            text = "NYXVAULT"
            textSize = 29f
            letterSpacing = 0.16f
            setTextColor(Color.rgb(153, 200, 255))
            typeface = Typeface.create("sans-serif", Typeface.BOLD)
        })
        root.addView(TextView(this).apply {
            text = "PERSONAL AI  •  LOCAL BRAIN + LIVE WEB RESEARCH"
            textSize = 10f
            letterSpacing = 0.12f
            setTextColor(muted)
            setPadding(0, dp(3), 0, dp(14))
        })
        val topRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        topRow.addView(TextView(this).apply {
            text = " CHAT MODE "
            textSize = 12f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(textColor)
            background = rounded(accent, 18)
            setPadding(dp(12), dp(10), dp(12), dp(10))
        })
        val teacher = makeButton("TEACHER").apply { textSize = 10f; setOnClickListener { openTeacherGate() } }
        topRow.addView(teacher, LinearLayout.LayoutParams(0, dp(40), 1f).apply { marginStart = dp(6) })
        webButton = makeButton("WEB: OFF").apply { textSize = 10f; setOnClickListener {
            webEnabled = !webEnabled
            text = if (webEnabled) "WEB: ON" else "WEB: OFF"
            updateStatus()
        } }
        topRow.addView(webButton, LinearLayout.LayoutParams(0, dp(40), 1f).apply { marginStart = dp(6) })
        modelButton = makeButton(
            if (brain.hasTransformer) "MODEL: ON"
            else if (modelLoadError != null) "MODEL: ERROR"
            else "MODEL: OFF"
        ).apply {
            textSize = 9f
            setOnClickListener { showModelMenu() }
        }
        topRow.addView(modelButton, LinearLayout.LayoutParams(0, dp(40), 1f).apply { marginStart = dp(6) })
        root.addView(topRow)

        val toolsRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        modeButton = makeButton("MODE: ОБЫЧНЫЙ").apply { textSize = 9f; setOnClickListener { chooseMode() } }
        toolsRow.addView(modeButton, LinearLayout.LayoutParams(0, dp(38), 1f).apply { topMargin = dp(7); marginEnd = dp(5) })
        val memory = makeButton("MEMORY").apply { textSize = 10f; setOnClickListener { showMemory() } }
        toolsRow.addView(memory, LinearLayout.LayoutParams(0, dp(38), 1f).apply { topMargin = dp(7); marginEnd = dp(5) })
        voiceButton = makeButton("VOICE").apply { textSize = 10f; setOnClickListener {
            AlertDialog.Builder(this@MainActivity).setTitle("Голосовой режим")
                .setItems(arrayOf("🎙 Распознать речь", if (voiceOutput) "Отключить озвучивание" else "Включить озвучивание")) { _, which ->
                    if (which == 0) chooseSpeechLanguage() else {
                        voiceOutput = !voiceOutput
                        voiceButton.text = if (voiceOutput) "VOICE: ON" else "VOICE"
                        if (!voiceOutput) tts?.stop()
                    }
                }.show()
        } }
        toolsRow.addView(voiceButton, LinearLayout.LayoutParams(0, dp(38), 1f).apply { topMargin = dp(7) })
        root.addView(toolsRow)

        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = rounded(panel, 20)
            setPadding(dp(12), dp(12), dp(12), dp(10))
        }
        scroll = ScrollView(this)
        messages = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(2), dp(2), dp(2), dp(8))
        }
        scroll.addView(messages)
        card.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))
        root.addView(card, LinearLayout.LayoutParams(-1, 0, 1f).apply { topMargin = dp(14) })

        status = TextView(this).apply {
            textSize = 11f
            setTextColor(muted)
            setPadding(dp(3), dp(10), dp(3), dp(8))
        }
        root.addView(status)

        val composer = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        input = EditText(this).apply {
            hint = "Напиши сообщение..."
            setHintTextColor(muted)
            setTextColor(textColor)
            textSize = 15f
            maxLines = 1
            imeOptions = EditorInfo.IME_ACTION_SEND
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            background = rounded(Color.rgb(24, 38, 61), 14)
            setPadding(dp(14), 0, dp(14), 0)
            setOnEditorActionListener { _, action, _ ->
                if (action == EditorInfo.IME_ACTION_SEND) { sendMessage(); true } else false
            }
        }
        composer.addView(input, LinearLayout.LayoutParams(0, dp(52), 1f))
        val send = makeButton("➤").apply { textSize = 20f; setOnClickListener { sendMessage() } }
        composer.addView(send, LinearLayout.LayoutParams(dp(54), dp(52)).apply { marginStart = dp(8) })
        root.addView(composer)
        setContentView(root)
    }

    private fun sendMessage() {
        val question = input.text.toString().trim()
        if (question.isEmpty() || busy) return
        input.text.clear()
        addMessage(question, true)
        if (handleMemoryCommand(question)) return
        val questionTokens = tokenize(question)
        val wantsMemory = listOf("что ты помнишь", "покажи память", "мои заметки", "что сохранено")
            .any { question.lowercase(Locale.ROOT).contains(it) }
        val relevantMemory = if (wantsMemory) {
            memoryStore.all()
        } else {
            memoryStore.all().filter { fact ->
                tokenize(fact).intersect(questionTokens).size >= 2
            }.take(3)
        }
        val context = conversationMemory.recent().dropLast(1).takeLast(6).joinToString("\n") { row ->
            (if (row.first) "Пользователь: " else "NYXVAULT: ") + row.second
        }
        busy = true
        val shouldUseWeb = webEnabled && !isCasualGreeting(question)
        status.text = if (shouldUseWeb) {
            "● NYXVAULT THINKING  •  ищу свежие источники..."
        } else {
            "● NYXVAULT THINKING  •  генерирую ответ локально..."
        }
        Thread {
            val modeInstruction = when (currentMode) {
                "Учитель" -> "Режим преподавателя: объясняй по шагам простым языком, приводи уместный пример и проверяй понимание."
                "Разработчик" -> "Режим разработчика: разбирай техническую задачу, предлагай рабочее решение и отмечай важные ограничения."
                "Исследователь" -> "Режим исследователя: отделяй подтверждённые факты от предположений и сравнивай источники."
                "Детектив" -> "Режим анализа: проверяй логику, ищи противоречия и объясняй выводы."
                else -> ""
            }
            val memoryContext = when {
                relevantMemory.isNotEmpty() ->
                    "Факты из личной памяти пользователя (используй только по смыслу):\n" + relevantMemory.joinToString("\n")
                wantsMemory -> "Личная память пользователя пока пуста."
                else -> ""
            }
            val baseContext = listOf(modeInstruction, context, memoryContext)
                .filter { it.isNotBlank() }
                .joinToString("\n\n")

            val searchQuery = when (currentMode) {
                "Учитель" -> "$question пошаговое объяснение учебный материал"
                "Разработчик" -> "$question programming documentation code examples"
                "Исследователь" -> "$question research scientific sources"
                "Детектив" -> "$question logical analysis evidence contradictions"
                else -> question
            }
            val hits = if (shouldUseWeb) {
                try { WebResearch.search(searchQuery) } catch (_: Exception) { emptyList() }
            } else {
                emptyList()
            }
            val webContext = if (hits.isEmpty()) "" else buildString {
                append("МАТЕРИАЛЫ ИЗ ВЕБ-ПОИСКА (проверь их смысл и составь самостоятельный ответ):\n")
                hits.take(5).forEach { hit ->
                    append("Заголовок: ").append(hit.title).append("\n")
                    append("Фрагмент: ").append(hit.snippet).append("\n")
                    append("URL: ").append(hit.url).append("\n\n")
                }
            }
            val answer = findAnswer(question, listOf(baseContext, webContext)
                .filter { it.isNotBlank() }
                .joinToString("\n\n"))
            val response = buildString {
                append(answer)
                if (shouldUseWeb && hits.isEmpty()) {
                    append("\n\nВеб-поиск не сработал. Ответ сформирован локальной моделью.")
                } else if (hits.isNotEmpty()) {
                    append("\n\nИСТОЧНИКИ\n")
                    append(hits.take(5).joinToString("\n\n") { "• ${it.title}\n${it.url}" })
                }
            }
            runOnUiThread {
                addMessage(response, false)
                busy = false
                updateStatus()
            }
        }.start()
    }

    private fun isCasualGreeting(value: String): Boolean {
        val normalized = value.lowercase(Locale.ROOT)
            .replace('ё', 'е')
            .replace(Regex("[^\\p{L}\\p{N}\\s]"), " ")
            .trim()
            .replace(Regex("\\s+"), " ")
        return setOf(
            "привет", "приветик", "здравствуй", "здравствуйте", "доброе утро",
            "добрый день", "добрый вечер", "салам", "салом", "ассалому алейкум",
            "салом алейкум", "hello", "hi", "hey"
        ).any { greeting -> normalized == greeting || normalized.startsWith(greeting + " ") }
    }

    private fun addMessage(value: String, fromUser: Boolean) {
        if (::conversationMemory.isInitialized) conversationMemory.add(value, fromUser)
        if (!fromUser && voiceOutput && ttsReady) {
            tts?.speak(value.take(2500), TextToSpeech.QUEUE_FLUSH, null, "nyxvault_reply")
        }
        val bubble = TextView(this).apply {
            text = value
            textSize = 14f
            setTextColor(textColor)
            setPadding(dp(13), dp(10), dp(13), dp(10))
            background = rounded(if (fromUser) Color.rgb(32, 76, 124) else Color.rgb(28, 43, 67), 16)
        }
        val row = LinearLayout(this).apply {
            gravity = if (fromUser) Gravity.END else Gravity.START
            setPadding(0, dp(5), 0, dp(5))
            addView(bubble, LinearLayout.LayoutParams((resources.displayMetrics.widthPixels * 0.78f).toInt(), -2))
        }
        messages.addView(row)
        scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
    }

    private fun loadKnowledge() {
        val bundled = assets.open("knowledge.jsonl").bufferedReader(Charsets.UTF_8).use { it.readLines() }
        if (!knowledgeFile.exists()) {
            knowledgeFile.writeText(bundled.joinToString("\n", postfix = "\n"), Charsets.UTF_8)
        } else {
            // Upgrade existing installs without overwriting anything the user learned locally.
            val knownQuestions = knowledgeFile.readLines(Charsets.UTF_8).mapNotNull { line ->
                try { JSONObject(line).optString("question").trim().lowercase(Locale.ROOT) } catch (_: Exception) { null }
            }.toMutableSet()
            val additions = bundled.filter { line ->
                try {
                    val q = JSONObject(line).optString("question").trim().lowercase(Locale.ROOT)
                    q.isNotEmpty() && knownQuestions.add(q)
                } catch (_: Exception) { false }
            }
            if (additions.isNotEmpty()) knowledgeFile.appendText(additions.joinToString("\n", prefix = "\n", postfix = "\n"), Charsets.UTF_8)
        }
        examples = knowledgeFile.readLines(Charsets.UTF_8).mapNotNull { line ->
            try {
                val row = JSONObject(line)
                val q = row.optString("question").trim()
                val a = row.optString("answer").trim()
                if (q.isNotEmpty() && a.isNotEmpty()) Example(q, a) else null
            } catch (_: Exception) { null }
        }.toMutableList()
    }

    private fun tokenize(value: String): Set<String> = IntelligenceEngine.tokens(value)

    private fun findAnswer(question: String, context: String = ""): String = brain.answer(question, examples, context)

    private fun openTeacherGate() {
        val prefs = getSharedPreferences("nyxvault", MODE_PRIVATE)
        val savedHash = prefs.getString("teacher_password_hash", null)
        val savedSalt = prefs.getString("teacher_password_salt", null)
        val legacyPassword = prefs.getString("teacher_password", null)
        val hasPassword = (savedHash != null && savedSalt != null) || legacyPassword != null
        val field = EditText(this).apply {
            hint = if (!hasPassword) "Создай пароль (минимум 8 символов)" else "Пароль Teacher Mode"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
        }
        AlertDialog.Builder(this)
            .setTitle(if (!hasPassword) "Настройка Teacher Mode" else "Вход в Teacher Mode")
            .setMessage(if (!hasPassword) "Пароль будет храниться как PBKDF2-хэш с солью на этом телефоне." else "Введи свой пароль.")
            .setView(field)
            .setNegativeButton("Отмена", null)
            .setPositiveButton(if (!hasPassword) "Создать" else "Войти") { _, _ ->
                val value = field.text.toString()
                if (!hasPassword) {
                    if (value.length < 8) toast("Пароль должен содержать минимум 8 символов.")
                    else {
                        saveTeacherPassword(prefs, value)
                        teacherUnlocked = true
                        showTeacherEditor()
                    }
                } else {
                    val valid = if (savedHash != null && savedSalt != null) {
                        verifyTeacherPassword(value, savedSalt, savedHash)
                    } else value == legacyPassword
                    if (valid) {
                        if (legacyPassword != null) saveTeacherPassword(prefs, value)
                        teacherUnlocked = true
                        showTeacherEditor()
                    } else toast("Неверный пароль.")
                }
            }.show()
    }

    private fun saveTeacherPassword(prefs: android.content.SharedPreferences, password: String) {
        val saltBytes = ByteArray(16).also { SecureRandom().nextBytes(it) }
        val salt = Base64.encodeToString(saltBytes, Base64.NO_WRAP)
        val hash = hashTeacherPassword(password, saltBytes)
        prefs.edit().putString("teacher_password_salt", salt)
            .putString("teacher_password_hash", hash)
            .remove("teacher_password").apply()
    }

    private fun verifyTeacherPassword(password: String, salt: String, expectedHash: String): Boolean {
        return try {
            val saltBytes = Base64.decode(salt, Base64.NO_WRAP)
            val actual = Base64.decode(hashTeacherPassword(password, saltBytes), Base64.NO_WRAP)
            val expected = Base64.decode(expectedHash, Base64.NO_WRAP)
            java.security.MessageDigest.isEqual(actual, expected)
        } catch (_: Exception) { false }
    }

    private fun hashTeacherPassword(password: String, salt: ByteArray): String {
        val spec = PBEKeySpec(password.toCharArray(), salt, 120_000, 256)
        return try {
            Base64.encodeToString(SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256")
                .generateSecret(spec).encoded, Base64.NO_WRAP)
        } finally { spec.clearPassword() }
    }

    private fun showTeacherEditor() {
        if (!teacherUnlocked) return
        val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(20), dp(8), dp(20), 0) }
        val q = EditText(this).apply { hint = "Вопрос"; setTextColor(textColor) }
        val a = EditText(this).apply { hint = "Проверенный ответ"; minLines = 4; gravity = Gravity.TOP; setTextColor(textColor) }
        box.addView(q)
        box.addView(a)
        AlertDialog.Builder(this)
            .setTitle("Обучить NYXVAULT")
            .setMessage("Добавь вопрос и правильный ответ. Он сохранится на этом устройстве.")
            .setView(box)
            .setNegativeButton("Закрыть", null)
            .setNeutralButton("Выйти") { _, _ -> teacherUnlocked = false; toast("Teacher Mode заблокирован.") }
            .setPositiveButton("Сохранить") { _, _ ->
                val question = q.text.toString().trim()
                val answer = a.text.toString().trim()
                if (question.isBlank() || answer.isBlank()) toast("Заполни оба поля.")
                else try {
                    knowledgeFile.appendText(JSONObject().put("question", question).put("answer", answer).toString() + "\n", Charsets.UTF_8)
                    loadKnowledge()
                    updateStatus()
                    toast("Знание сохранено и добавлено в индекс.")
                } catch (e: Exception) { toast("Не удалось сохранить: ${e.message}") }
            }.show()
    }

    private fun handleMemoryCommand(question: String): Boolean {
        val q = question.trim()
        val lower = q.lowercase(Locale.ROOT)
        val prefixes = listOf("запомни:", "запомни ", "remember:")
        val prefix = prefixes.firstOrNull { lower.startsWith(it) }
        if (prefix != null) {
            val fact = q.substring(prefix.length).trim()
            if (fact.isBlank()) addMessage("Напиши факт после команды. Например: Запомни: я изучаю C++.", false)
            else addMessage(if (memoryStore.add(fact)) "Сохранил в локальную память: $fact" else "Этот факт уже есть в памяти.", false)
            return true
        }
        return false
    }

    private fun showMemory() {
        val facts = memoryStore.all()
        val content = EditText(this).apply {
            setText(facts.mapIndexed { i, v -> "${i + 1}. $v" }.joinToString("\\n"))
            setTextColor(textColor)
            minLines = 5
            gravity = Gravity.TOP
            hint = "Локальная память NYXVAULT"
            isFocusable = false
        }
        AlertDialog.Builder(this)
            .setTitle("LONG-TERM MEMORY")
            .setMessage("Факты хранятся только на этом устройстве. Добавляй через чат: Запомни: ...")
            .setView(content)
            .setNeutralButton("Очистить память") { _, _ ->
                AlertDialog.Builder(this).setMessage("Удалить все сохранённые факты?").setNegativeButton("Отмена", null)
                    .setPositiveButton("Удалить") { _, _ -> memoryStore.clear(); toast("Локальная память очищена.") }.show()
            }
            .setPositiveButton("Закрыть", null).show()
    }

    private fun chooseMode() {
        val modes = arrayOf("Обычный", "Учитель", "Разработчик", "Исследователь", "Детектив")
        AlertDialog.Builder(this).setTitle("Режим NYXVAULT").setItems(modes) { _, which ->
            currentMode = modes[which]
            modeButton.text = "MODE: " + currentMode.uppercase(Locale.ROOT)
            updateStatus()
        }.show()
    }

    private fun chooseSpeechLanguage() {
        AlertDialog.Builder(this).setTitle("Язык распознавания")
            .setItems(arrayOf("Русский", "Тоҷикӣ")) { _, which ->
                val locale = if (which == 1) Locale("tg", "TJ") else Locale("ru", "RU")
                val result = tts?.setLanguage(locale)
                if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                    toast("Синтез речи для выбранного языка не поддерживается этим TTS. Распознавание всё равно можно попробовать.")
                }
                startVoiceInput(if (which == 1) "tg-TJ" else "ru-RU")
            }.show()
    }

    private fun startVoiceInput(language: String) {
        if (checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            pendingSpeechLanguage = language
            requestPermissions(arrayOf(android.Manifest.permission.RECORD_AUDIO), audioPermissionCode)
            return
        }
        if (!packageManager.queryIntentActivities(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH), 0).isNullOrEmpty()) {
            val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                putExtra(RecognizerIntent.EXTRA_LANGUAGE, language)
                putExtra(RecognizerIntent.EXTRA_PROMPT, if (language.startsWith("tg")) "Сӯҳбат кунед" else "Говори")
                putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            }
            startActivityForResult(intent, speechRequestCode)
        } else toast("На телефоне нет доступного сервиса распознавания речи.")
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == audioPermissionCode && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            startVoiceInput(pendingSpeechLanguage)
        } else if (requestCode == audioPermissionCode) toast("Доступ к микрофону не предоставлен.")
    }

    @Deprecated("Deprecated in Android API, kept for compatibility")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == speechRequestCode) {
            if (resultCode == RESULT_OK) {
                val spoken = data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()
                if (!spoken.isNullOrBlank()) { input.setText(spoken); sendMessage() }
            }
            return
        }
        if (resultCode != RESULT_OK || data?.data == null) return
        if (requestCode == modelFileRequestCode || requestCode == tokenizerFileRequestCode) {
            val fileName = if (requestCode == modelFileRequestCode) "nyxvault.onnx" else "tokenizer_mobile.json"
            try {
                val directory = File(filesDir, "nyxvault_model").apply { mkdirs() }
                val target = File(directory, fileName)
                val stream = contentResolver.openInputStream(data.data!!)
                    ?: throw IllegalStateException("Не удалось открыть выбранный файл")
                stream.use { source -> target.outputStream().use { destination -> source.copyTo(destination) } }
                reloadTransformer(notify = true)
            } catch (error: Exception) {
                toast("Не удалось импортировать файл: ${error.message ?: "ошибка"}")
            }
        }
    }

    override fun onDestroy() {
        tts?.stop()
        tts?.shutdown()
        brain.close()
        super.onDestroy()
    }

    private fun modelDiagnosticText(): String {
        val directory = File(filesDir, "nyxvault_model")
        val model = File(directory, "nyxvault.onnx")
        val tokenizer = File(directory, "tokenizer_mobile.json")
        val appVersion = packageManager.getPackageInfo(packageName, 0).versionCode
        val installedVersion = getSharedPreferences("nyxvault", MODE_PRIVATE)
            .getInt("bundled_model_version_code", 0)
        return buildString {
            append("Состояние Transformer: ")
                .append(if (brain.hasTransformer) "подключён" else "не подключён")
                .append("\nВерсия приложения: ").append(appVersion)
                .append("\nВерсия встроенной модели: ").append(installedVersion)
                .append("\nONNX-файл: ")
                .append(if (model.isFile) "есть, ${model.length()} байт" else "ОТСУТСТВУЕТ")
                .append("\nТокенизатор: ")
                .append(if (tokenizer.isFile) "${tokenizer.length()} байт" else "ОТСУТСТВУЕТ")
                .append("\nПроверка токенизатора: ")
                .append(if (isValidBundledTokenizer(tokenizer)) "пройдена" else "НЕ ПРОЙДЕНА")
            if (!modelLoadError.isNullOrBlank()) {
                append("\n\nПРИЧИНА ОШИБКИ:\n").append(modelLoadError)
            }
        }
    }

    private fun showModelMenu() {
        AlertDialog.Builder(this)
            .setTitle("Единый мозг NYXVAULT")
            .setItems(arrayOf(
                "Импортировать обученную модель (.onnx)",
                "Импортировать tokenizer_mobile.json",
                "Состояние модели и причина ошибки",
                "Повторить загрузку модели"
            )) { _, which ->
                when (which) {
                    0 -> openModelPicker(modelFileRequestCode, "application/octet-stream")
                    1 -> openModelPicker(tokenizerFileRequestCode, "application/json")
                    2 -> AlertDialog.Builder(this)
                        .setTitle("Диагностика Transformer")
                        .setMessage(modelDiagnosticText())
                        .setPositiveButton("Закрыть", null)
                        .setNeutralButton("Повторить") { _, _ ->
                            reloadTransformer(notify = true)
                            AlertDialog.Builder(this)
                                .setTitle("Результат загрузки")
                                .setMessage(modelDiagnosticText())
                                .setPositiveButton("Закрыть", null)
                                .show()
                        }
                        .show()
                    3 -> {
                        reloadTransformer(notify = true)
                        AlertDialog.Builder(this)
                            .setTitle("Результат загрузки")
                            .setMessage(modelDiagnosticText())
                            .setPositiveButton("Закрыть", null)
                            .show()
                    }
                }
            }.show()
    }

    private fun openModelPicker(requestCode: Int, mimeType: String) {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = mimeType
        }
        startActivityForResult(intent, requestCode)
    }

    private fun isValidBundledTokenizer(file: File): Boolean {
        if (!file.isFile || file.length() < BundledModelInstallPolicy.MIN_TOKENIZER_BYTES) return false
        return try {
            val root = JSONObject(file.readText(Charsets.UTF_8))
            root.getJSONObject("vocab").length() == 8000 &&
                root.getJSONArray("merges").length() > 0 &&
                root.optString("unk_token") == "[UNK]" &&
                root.optString("eos_token") == "[EOS]"
        } catch (_: Exception) {
            false
        }
    }

    private fun installBundledModel() {
        val preferences = getSharedPreferences("nyxvault", MODE_PRIVATE)
        val installedVersion = preferences.getInt("bundled_model_version_code", 0)
        val appVersion = packageManager.getPackageInfo(packageName, 0).versionCode
        val directory = File(filesDir, "nyxvault_model").apply { mkdirs() }
        val modelFile = File(directory, "nyxvault.onnx")
        val tokenizerFile = File(directory, "tokenizer_mobile.json")
        val tokenizerValid = isValidBundledTokenizer(tokenizerFile)

        // Old releases stored only a version marker. Recover automatically when
        // that marker survived but one of the actual private model files is gone.
        val shouldInstall = BundledModelInstallPolicy.shouldInstall(
            installedVersion = installedVersion,
            appVersion = appVersion,
            modelExists = modelFile.isFile,
            modelBytes = modelFile.length(),
            tokenizerValid = tokenizerValid
        )
        if (!shouldInstall) return

        listOf("nyxvault.onnx", "tokenizer_mobile.json").forEach { name ->
            val target = File(directory, name)
            val temporary = File(directory, "$name.tmp")
            if (temporary.exists()) temporary.delete()
            assets.open("nyxvault_model/$name").use { source ->
                temporary.outputStream().use { destination -> source.copyTo(destination) }
            }
            if (name == "nyxvault.onnx" &&
                temporary.length() < BundledModelInstallPolicy.MIN_MODEL_BYTES
            ) {
                temporary.delete()
                throw IllegalStateException("Встроенная ONNX-модель неполная или пустая.")
            }
            if (target.exists() && !target.delete()) {
                temporary.delete()
                throw IllegalStateException("Не удалось заменить старый файл модели: $name")
            }
            if (!temporary.renameTo(target)) {
                temporary.delete()
                throw IllegalStateException("Не удалось обновить встроенный файл модели: $name")
            }
        }

        if (!isValidBundledTokenizer(tokenizerFile)) {
            throw IllegalStateException("Встроенный токенизатор повреждён или имеет неверный словарь.")
        }
        if (modelFile.length() < BundledModelInstallPolicy.MIN_MODEL_BYTES) {
            throw IllegalStateException("Встроенная ONNX-модель не прошла проверку размера.")
        }
        if (!preferences.edit().putInt("bundled_model_version_code", appVersion).commit()) {
            throw IllegalStateException("Не удалось сохранить версию установленной модели.")
        }
        modelLoadError = null
    }

    private fun reloadTransformer(notify: Boolean) {
        val directory = File(filesDir, "nyxvault_model")
        val model = File(directory, "nyxvault.onnx")
        val tokenizer = File(directory, "tokenizer_mobile.json")
        if (!model.isFile || !tokenizer.isFile) {
            modelLoadError = "Не найдены встроенные файлы ONNX-модели или токенизатора."
            modelButtonOrNull("MODEL: MISSING")
            if (notify) toast(modelLoadError!!)
            return
        }
        try {
            brain.loadTransformer(model, tokenizer)
            modelLoadError = null
            modelButtonOrNull("MODEL: ON")
            if (notify) toast("Transformer подключён к единому ядру NYXVAULT.")
        } catch (error: Exception) {
            modelLoadError = generateSequence(error as Throwable?) { it.cause }
                .take(5)
                .joinToString("\\n") {
                    "${it.javaClass.simpleName}: ${it.message ?: "без текста ошибки"}"
                }
            modelButtonOrNull("MODEL: ERROR")
            if (notify) toast("Не удалось загрузить модель. Открой MODEL → Состояние модели.")
            android.util.Log.e("NYXVAULT", "Transformer loading failed", error)
        }
    }

    private fun modelButtonOrNull(label: String) {
        if (::modelButton.isInitialized) modelButton.text = label
        if (::status.isInitialized) updateStatus()
    }

    private fun updateStatus() {
        val modelState = when {
            brain.hasTransformer -> "GPT ON"
            modelLoadError != null -> "MODEL ERROR"
            else -> "BASE"
        }
        status.text = "● ${if (webEnabled) "WEB ON" else "OFFLINE"} • ${currentMode.uppercase(Locale.ROOT)} • ${examples.size} знаний • $modelState • ${if (busy) "анализ..." else "готов"}"
    }

    private fun makeButton(label: String) = Button(this).apply {
        text = label
        isAllCaps = false
        textSize = 14f
        setTextColor(Color.WHITE)
        background = rounded(accent, 14)
        minHeight = 0
        minimumHeight = 0
        setPadding(dp(10), 0, dp(10), 0)
    }

    private fun rounded(color: Int, radius: Int) = GradientDrawable().apply {
        setColor(color)
        cornerRadius = dp(radius).toFloat()
    }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()
    private fun toast(value: String) = android.widget.Toast.makeText(this, value, android.widget.Toast.LENGTH_SHORT).show()
}
