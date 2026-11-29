package com.nyxvault.app

data class StudyLesson(val title: String, val explanation: String, val example: String, val practice: String)

object AcademyEngine {
    private val lessons = listOf(
        StudyLesson("Python: переменные и типы",
            "Переменная — имя, связанное со значением. Python определяет тип во время выполнения: int — целые числа, float — дробные, str — текст, bool — логическое значение.",
            "age = 17\nprice = 12.5\nname = \"Alex\"\nprint(name, age)",
            "Создай переменную city и выведи её через print()."),
        StudyLesson("Python: условия",
            "if проверяет условие, elif проверяет следующий вариант, else выполняется, если предыдущие условия ложны. Для сравнения используют ==, !=, <, >, <= и >=.",
            "score = 75\nif score >= 60:\n    print(\"Зачёт\")\nelse:\n    print(\"Повтори тему\")",
            "Что выведет программа, если score равен 45?"),
        StudyLesson("Python: циклы",
            "Цикл повторяет действия. for перебирает последовательность или range(), while работает, пока условие истинно. У while обязательно продумай условие остановки.",
            "for number in range(1, 4):\n    print(number)  # 1, 2, 3",
            "С помощью for выведи числа от 1 до 5."),
        StudyLesson("Python: функции",
            "Функция — именованный блок кода для повторного использования. def объявляет функцию, параметры передают данные, return возвращает результат.",
            "def square(number):\n    return number * number\nprint(square(4))  # 16",
            "Напиши функцию double(x), которая возвращает x * 2."),
        StudyLesson("C++: переменные",
            "В C++ тип переменной объявляется явно. int — целые числа, double — дробные, bool — логическое значение, std::string — текст. std::cout выводит данные.",
            "#include <iostream>\nint main() { int score = 100; std::cout << score; }",
            "Объяви int score со значением 100 и выведи его."),
        StudyLesson("Алгебра: линейное уравнение",
            "Чтобы решить ax + b = c, вычти b из обеих частей, затем раздели обе части на a, если a не равно нулю. Выполняй одинаковые операции слева и справа.",
            "3x + 5 = 20\n3x = 15\nx = 5\nПроверка: 3·5 + 5 = 20.",
            "Реши 4x + 7 = 31 и покажи шаги."),
        StudyLesson("Математика: дроби",
            "В дроби a/b числитель показывает количество частей, знаменатель — на сколько равных частей разделено целое. При разных знаменателях сначала находят общий знаменатель.",
            "1/4 + 2/4 = 3/4\n1/2 + 1/3 = 3/6 + 2/6 = 5/6",
            "Вычисли 1/3 + 1/6 и сократи результат."),
        StudyLesson("Физика: скорость",
            "Средняя скорость равна пути, делённому на время: v = s/t. В СИ путь измеряют в метрах, время — в секундах, скорость — в м/с.",
            "s = 100 м, t = 20 с\nv = 100 / 20 = 5 м/с",
            "Велосипедист проехал 60 м за 12 с. Найди скорость."),
        StudyLesson("Химия: строение атома",
            "Атом состоит из ядра и электронной оболочки. В ядре находятся положительно заряженные протоны и нейтральные нейтроны. Электроны имеют отрицательный заряд.",
            "В нейтральном атоме число электронов равно числу протонов.",
            "Какая частица имеет отрицательный электрический заряд?"),
        StudyLesson("Биология: клетка",
            "Клетка — основная структурная и функциональная единица живых организмов. Мембрана отделяет клетку от среды и регулирует обмен веществ. ДНК хранит наследственную информацию.",
            "Мембрана служит границей клетки и контролирует поступление и выход веществ.",
            "Назови две функции клеточной мембраны."),
        StudyLesson("Godot: игровой цикл",
            "Godot вызывает _process(delta) каждый кадр, а _physics_process(delta) — с фиксированным физическим шагом. Первый подходит для визуальных обновлений, второй — для движения и физики.",
            "func _physics_process(delta):\n    velocity.x = speed * direction\n    move_and_slide()",
            "Почему движение CharacterBody3D обычно обновляют в _physics_process()?"),
        StudyLesson("Нейросети: обучение и веса",
            "Нейросеть — вычислительная модель с параметрами (весами). Во время обучения алгоритм оценивает ошибку и изменяет веса, чтобы уменьшать функцию потерь. Добавление факта в базу знаний само по себе не меняет веса.",
            "Если модель предсказала 8 вместо 10, функция потерь измеряет ошибку, а алгоритм обучения обновляет параметры.",
            "Чем отличается добавление факта в базу знаний от обучения весов нейросети?")
    )

    fun respond(text: String, teacherMode: Boolean = false): String? {
        val q = text.lowercase()
        val explicit = listOf("урок", "lesson").any { q.contains(it) }
        val quiz = listOf("тест", "практика", "quiz").any { q.contains(it) }
        if (!teacherMode && !explicit && !quiz) return null
        // Match the requested topic before the broad language name, so
        // "урок Python: циклы" selects loops rather than the generic variables lesson.
        val index = when {
            listOf("услов", "if").any { q.contains(it) } -> 1
            listOf("цикл", "for", "while").any { q.contains(it) } -> 2
            listOf("функц", "def", "return").any { q.contains(it) } -> 3
            listOf("переменн", "тип int", "типы данных").any { q.contains(it) } -> 0
            listOf("c++", "с++", "cpp").any { q.contains(it) } -> 4
            listOf("алгеб", "уравнен").any { q.contains(it) } -> 5
            listOf("дроб").any { q.contains(it) } -> 6
            listOf("физик", "скорост").any { q.contains(it) } -> 7
            listOf("хими", "атом").any { q.contains(it) } -> 8
            listOf("биолог", "клет").any { q.contains(it) } -> 9
            listOf("godot", "гдот").any { q.contains(it) } -> 10
            listOf("нейросет", "нейрон", "вес").any { q.contains(it) } -> 11
            listOf("python", "питон").any { q.contains(it) } -> 0
            else -> -1
        }
        if (index < 0) return "NYXVAULT ACADEMY • ПЛАН ОБУЧЕНИЯ\n\nДоступные уроки:\n" +
            lessons.joinToString("\n") { "• " + it.title } +
            "\n\nНапиши, например: «Объясни Python: циклы» или «Урок по физике: скорость»."
        val lesson = lessons[index]
        return if (quiz) {
            "NYXVAULT ACADEMY • ПРАКТИКА\n" + lesson.title + "\n\n" + lesson.practice +
                "\n\nСначала реши самостоятельно. Затем напиши свой ответ — я покажу разбор темы."
        } else {
            "NYXVAULT ACADEMY • УРОК\n" + lesson.title + "\n\nОБЪЯСНЕНИЕ\n" +
                lesson.explanation + "\n\nПРИМЕР\n" + lesson.example + "\n\nПРАКТИКА\n" + lesson.practice
        }
    }
}
