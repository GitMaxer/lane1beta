# M398 — приобретение скрытой геометрии переходов из наблюдений

Результат отличается от M396/M397: **никаких конечных состояний, названий действий или эталонной топологии в FIT/CAL**. Шесть opaque action IDs произвольно перенумеровываются; вход — 6 измеренных delta каналов на действие. Ограниченная гипотеза заранее задана: полный направленный граф 3 неизвестных состояний, 6 рёбер. 720 назначений сводятся к 60 различным incidence Gram топологиям (переименование узлов/глобальное изменение ориентации неидентифицируемы). Для каждого G=B Bᵀ, BᵀB=6I-2J, P=G/6 — точная проекция rank2. FIT score — средняя положительная доля энергии PX сверх изотропной rank fraction 1/3 по каналам. Независимый CAL должен предпочесть тот же уникальный winner при gap≥1e-6 (численная отсечка, не статистический риск). HELD только оценка. Raw/centered/mean стратегии, искусственный контроль независимо перемешивает action assignments для каждого участника.

24 новые случайные разбиения (после отдельно exploratory 24 seed; лица повторяются между split), внутри каждого 13 FIT/9 CAL/7 HELD реально измеренных HAPT участников. Oracle — HAPT posture annotations, используется только в benchmark после выдачи graph. Не новое физическое вмешательство и не речевое обучение.

|Режим|FIT oracle exact|CAL qualified, правильные|HELD vote совпал с FIT (все)|HELD совпал среди qualified|
|---|---:|---:|---:|---:|
| Raw full profiles |23/24|23/24|16/24|16/23|
| Centered profiles|21/24|16/24|14/24|10/16|
| Pooled mean baseline|19/24|11/24|11/24|8/11|
| Independently shuffled negative|n/a|2/24 допущены|n/a|n/a|

Raw: 70/72 inverse pairs открыты правильно в FIT. 23/23 CAL-qualified topology совпадают с annotated signed incidence Gram, при отзыве одного pinned source все 23 старых receipt отклонены. **Но 2/24 искусственных shuffled negatives проходят простой agreement gate**, а HELD consistency неполна. Поэтому механизм пока не может самозаписывать знание; graph receipt inferred, execution_permitted=false. 2/2 tests, synthetic known anonymous graph exact, all-zero calibration abstains; FIT/CAL group/source/content overlap refused. Это значимое приобретение геометрической структуры в **ограниченном известном 3-state hypothesis class**, не открытие числа состояний, не универсальная семантика, не доказательство native influence. Следующий шаг — permutation max-statistic qualification с полным учётом 60 кандидатов.
