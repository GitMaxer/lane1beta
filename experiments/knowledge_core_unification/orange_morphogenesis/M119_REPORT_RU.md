# M119 — рост только при измеренном исчерпании пластичности
В WISDM M118 fixed 256D полностью насыщался после первых волн.
Предзаданный trigger: средняя доля projected new drive <0.1
или ≤25 свободных slots. После первого роста base frozen, новая
волна получает zero-initial 256D afferent segment; до пяти сегментов.
Для каждого witnessed source chart исполняется только base+его
segment (старый narrow native path не меняется). Учим только
extra weights constrained inverse solve. Сравнение нового
предсказанного temporal-view с duplicate physical signature,
одинаковая размерность/доза. Не автоматическое открытие категорий.

2 независимых WISDM панели, 18 domains, 6 waves;
26496 physical component ticks, 15048 local measurements.
Все **9/9** grown waves улучшают new held local V против fixed
для каждого arm. Средний V 12.981→2.947 temporal (4.4×),
12.981→1.161 duplicate (11.2×). New spike Hamming .02817→.01545
temporal / .01086 duplicate. Старые trace digests **87/87**
на grown waves в каждом варианте; по всем волнам exact.
Однако temporal residual проиграл duplicate: полезность дополнительной
размерности здесь связана с высвобождением физических степеней
свободы, а не с доказанным преимуществом новой модальности.
Allocated logical rich slots1280/1536 к финалу (4/5 extra segments),
active512 на expanded wave; это не RSS. Реализация benchmark хранит
копии native receiver prefix, не production memory claim.
Следующий шаг — повторное использование свободной ёмкости
существующих segments, защита их старых charts и raw/shared базовый путь.
`M119_WISDM_GROWTH_RESULTS.json`; [WISDM](https://doi.org/10.24432/C5HK59).
