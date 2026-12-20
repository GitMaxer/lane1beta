# SPEECH-025 — Lexical Context Preservation

## Решение

**Статус: LAB-ONLY PARTIAL; production-внедрение пока не оправдано.** `lexical_residual` улучшил выбор первого токена и средний первый margin относительно Native, но ни в одной из 32 свободных выдач не получено точного полного продолжения. Следующий узкий участок — переход от различимого VSA/FF-признака к устойчивому шести-классовому raster/span/history и затем к правильной последовательности в SLL. Не менять production, checkpoint, физиологию или правила пластичности на основании этого результата.

## Выполнение и целостность

- Выполнено ровно 6 capture и 8 выбранных generation jobs; все 14 слотов имеют marker и `child_started`. Новых capture или fit-попыток не было. Выбранные generation-режимы: `['native', 'lexical_residual']`; train-only CV выбрал `history`, λ=`0.001`, кандидат `lexical_residual`.
- Семь адресных тестов `test025.py`: `Ran 7 tests`, `OK`. Изолированный preflight protected-команды прошёл с `PASS`; 12 production SHA-пинов совпали до/после запусков.
- Все 14 модельных запусков прошли через Windows Job Object. Минимальный записанный model cap: 2.45 ГБ; максимальный пик: 1.19 ГБ. GPU скрыт, один Torch-thread; чекпоинт не загружался. В capture/generation terminal: `checkpoint_loaded=false`, `learning_calls=0`.
- Все восемь генерационных трасс имеют независимый строгий rescore `PASS / COMPLETE`; полный словарь из шести BPE ID использовался на каждой позиции, позиционных масок не было.
- Изолированный запуск скриптов имел дефект упаковки: Python `-I` убирает каталог скрипта из `sys.path`, поэтому штатный вызов `rescore025.py` не мог импортировать соседний `rescore024.py`, а `fit025.py` — `protocol020.py`. Все шесть capture raw-трасс и все восемь model child завершились с return code 0; штатные post-run rescore вызовы завершались `ModuleNotFoundError`. Capture не повторялись. Точные предоставленные `rescore025.audit` и `fit025.main` были выполнены через отдельный explicit-lab-path bootstrap без изменения pinned источников; результаты сохранены в `analysis_bootstrap025.json` и `rescore_repair025.jsonl`. Первичные launcher ledgers оставлены неизменными.
- Исходный `session025.py` запустил все шесть capture, затем ожидаемо остановился на таком же `-I` import error в fit. После проверки raw-выходов были завершены fit и только восемь ранее неиспользованных generation slots по одному, с проверкой child/ledger/rescore между слотами. Ресурсного отказа не было.

## Сводка свободной генерации

| Режим | N | Свежие события | Eventless | Первый токен верен | Точный ответ | EOS в конце | Средний target margin первого шага | Средний target rank | Ошибка позиции |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| native | 16 | 14 | 2 | 2/16 | 0/16 | 12/16 | -0.642 | 2.71 | p0: 14, p1: 1, p2: 1 |
| lexical_residual | 16 | 14 | 2 | 5/16 | 0/16 | 12/16 | -0.166 | 2.64 | p0: 11, p1: 4, p3: 1 |

Парное сравнение 16 одинаковых prompt/seed/split: candidate выиграл первый токен в 5 случаях, потерял в 2; exact-ответ не выиграл и не потерял ни в одном случае. Свежесть первого события одинаковая: 14/16 в обоих режимах. У candidate 5/16 первых токенов правильны против 2/16 Native, но четыре из этих пяти ответов затем ошибаются на позиции 1, ещё один — на позиции 3. У Native среди первых ошибок 14 на позиции 0, по одной на позициях 1 и 2. Candidate распределение первых ошибок: 11 на позиции 0, 4 на позиции 1, 1 на позиции 3.

## Реальные свободные выдачи

Текст в кавычках — декодированная строка из raw-выхода; ведущий пробел BPE сохранён. `first rank` — ранг ожидаемого первого токена среди всех шести классов по фактическим logits, `margin` — его логит минус максимум конкурентов. `first error` — индекс первого несовпадающего BPE ID, включая ранний EOS/пустой вывод.

| Режим | Seed | Split | Prompt | Target | Generated text | Generated IDs | Target rank | Margin | First error | Exact |
|---|---:|---|---|---|---|---|---:|---:|---:|---|
| lexical_residual | 20263700 | heldout | I read articles. | I read. | " I" | [314, 50256] | 1 | +0.603 | 1 | no |
| lexical_residual | 20263700 | heldout | We read articles. | We read. | " read.." | [1100, 13, 13, 50256] | 2 | -0.089 | 0 | no |
| lexical_residual | 20263700 | heldout | I write articles. | I write. | " read" | [1100, 50256] | 4 | -2.297 | 0 | no |
| lexical_residual | 20263700 | heldout | We write articles. | We write. | ". read read" | [13, 1100, 1100, 50256] | 4 | -1.154 | 0 | no |
| lexical_residual | 20263700 | reserved | After breakfast I read pages. | I read. | "" | [50256] | 4 | -0.497 | 0 | no |
| lexical_residual | 20263700 | reserved | After breakfast we read pages. | We read. | " read" | [1100, 50256] | 2 | -0.314 | 0 | no |
| lexical_residual | 20263700 | reserved | After breakfast I write pages. | I write. | "" | [50256] | 4 | -0.497 | 0 | no |
| lexical_residual | 20263700 | reserved | After breakfast we write pages. | We write. | " We" | [775, 50256] | 1 | +2.359 | 1 | no |
| lexical_residual | 20263701 | heldout | I read articles. | I read. | "" | [] | — | — | 0 | no |
| lexical_residual | 20263701 | heldout | We read articles. | We read. | "" | [] | — | — | 0 | no |
| lexical_residual | 20263701 | heldout | I write articles. | I write. | " We write write..." | [775, 3551, 3551, 13, 13, 13] | 2 | -0.003 | 0 | no |
| lexical_residual | 20263701 | heldout | We write articles. | We write. | " We read." | [775, 1100, 13, 50256] | 1 | +0.003 | 1 | no |
| lexical_residual | 20263701 | reserved | After breakfast I read pages. | I read. | " I write. write.." | [314, 3551, 13, 3551, 13, 13] | 1 | +0.320 | 1 | no |
| lexical_residual | 20263701 | reserved | After breakfast we read pages. | We read. | " read" | [1100, 50256] | 4 | -0.476 | 0 | no |
| lexical_residual | 20263701 | reserved | After breakfast I write pages. | I write. | " I write. write." | [314, 3551, 13, 3551, 13, 50256] | 1 | +0.316 | 3 | no |
| lexical_residual | 20263701 | reserved | After breakfast we write pages. | We write. | " I write write." | [314, 3551, 3551, 13, 50256] | 6 | -0.593 | 0 | no |
| native | 20263700 | heldout | I read articles. | I read. | " read" | [1100, 50256] | 4 | -0.454 | 0 | no |
| native | 20263700 | heldout | We read articles. | We read. | " read" | [1100, 50256] | 4 | -0.454 | 0 | no |
| native | 20263700 | heldout | I write articles. | I write. | "" | [50256] | 3 | -1.714 | 0 | no |
| native | 20263700 | heldout | We write articles. | We write. | "" | [50256] | 3 | -1.714 | 0 | no |
| native | 20263700 | reserved | After breakfast I read pages. | I read. | "" | [50256] | 3 | -0.590 | 0 | no |
| native | 20263700 | reserved | After breakfast we read pages. | We read. | "" | [50256] | 3 | -0.590 | 0 | no |
| native | 20263700 | reserved | After breakfast I write pages. | I write. | " I write" | [314, 3551, 50256] | 1 | +0.000 | 2 | no |
| native | 20263700 | reserved | After breakfast we write pages. | We write. | " I write" | [314, 3551, 50256] | 1 | +0.000 | 0 | no |
| native | 20263701 | heldout | I read articles. | I read. | "" | [] | — | — | 0 | no |
| native | 20263701 | heldout | We read articles. | We read. | "" | [] | — | — | 0 | no |
| native | 20263701 | heldout | I write articles. | I write. | " I I" | [314, 314, 50256] | 1 | +0.000 | 1 | no |
| native | 20263701 | heldout | We write articles. | We write. | " I I" | [314, 314, 50256] | 1 | +0.000 | 0 | no |
| native | 20263701 | reserved | After breakfast I read pages. | I read. | ".. write write. read" | [13, 13, 3551, 3551, 13, 1100] | 3 | -0.793 | 0 | no |
| native | 20263701 | reserved | After breakfast we read pages. | We read. | ".. write write. read" | [13, 13, 3551, 3551, 13, 1100] | 3 | -0.793 | 0 | no |
| native | 20263701 | reserved | After breakfast I write pages. | I write. | " write" | [3551, 50256] | 4 | -0.947 | 0 | no |
| native | 20263701 | reserved | After breakfast we write pages. | We write. | " write" | [3551, 50256] | 4 | -0.947 | 0 | no |

## Где сохраняется и теряется лексический сигнал

Production `ziwago/organism/flat.py:1937-1955` присваивает вес `3.5 × (1 + 0.15 × position/sequence_length)` токенам длиной ≥4, не входящим в stop_words; остальные получают `0.25`. В обычном clause-пути `compute_clause_attractor_poles` (`flat.py:4843-4846`) `content_ids` фильтруются по длине ≥3 и stop_words; дополнительный subclause-путь также отбирает токены длиной ≥3. Поэтому в тестовых фразах `I read letters.` / `We read letters.` короткий субъект не входит в обычный ассоциативный запрос, хотя `read` и `letters` входят. Последний fallback (`flat.py:4917-4921`) выбирает токены длиной ≥4, но если таких нет, использует исходные `u_ids`; значит, короткие токены не исключены из каждого возможного fallback. Само взвешивание короткого токена при его включении даёт ему лишь `0.25`. Это pinned source факт, подтверждённый hash.

В эксперименте вмешательство происходило **после** штатной подготовки: native CA3 retrieval и физическая priming не менялись. Подготовка была идентична: все четыре mode×seed parity отчёта имеют n=20, ноль mismatches длины/источника/raster, max activity Δ=0 и native-query Δ=0. У субъектных minimal pairs filtered retrieval IDs совпали в каждой паре; Native query distance = 0. Candidate добавил отдельное downstream lexical представление: средняя выбранная query-distance по subject pairs — 0.326, по verb pairs — 0.764. Это показывает, что короткие слова можно протащить отдельно от ассоциативного поиска без изменения CA3.

### Train-only six-class diagnostic, held-out + reserved

Ниже — правильность/средний margin/средний rank линейного six-way probe, обученного только на train; позиции 0 (subject) и 1 (verb). Это диагностический probe, не дополнительная выходная голова и не production logits.

| Режим | Target position | input | ff | last raster | span | history |
|---|---|---|---|---|---|---|
| native | subject | input: 0/14, Δ=-1.213, rank̄=5.07; ff: 7/14, Δ=+0.000, rank̄=1.50; last_raster: 2/14, Δ=-0.384, rank̄=3.79; span: 2/14, Δ=-0.313, rank̄=2.79; history: 2/14, Δ=-0.358, rank̄=3.50 |
| native | verb | input: 9/16, Δ=-0.060, rank̄=1.75; ff: 13/16, Δ=+0.212, rank̄=1.56; last_raster: 2/16, Δ=-0.181, rank̄=3.88; span: 2/16, Δ=-0.365, rank̄=3.31; history: 6/16, Δ=-0.327, rank̄=3.06 |
| lexical_residual | subject | input: 0/14, Δ=-1.247, rank̄=5.50; ff: 7/14, Δ=+0.013, rank̄=1.57; last_raster: 2/14, Δ=-0.517, rank̄=3.43; span: 4/14, Δ=-0.190, rank̄=2.43; history: 4/14, Δ=-0.266, rank̄=2.86 |
| lexical_residual | verb | input: 12/16, Δ=+0.055, rank̄=1.38; ff: 13/16, Δ=+0.236, rank̄=1.50; last_raster: 6/16, Δ=-0.344, rank̄=2.81; span: 6/16, Δ=-0.275, rank̄=2.12; history: 4/16, Δ=-0.390, rank̄=2.62 |
| lexical_only | subject | input: 0/16, Δ=-1.082, rank̄=5.12; ff: 8/16, Δ=+0.042, rank̄=1.50; last_raster: 5/16, Δ=-0.270, rank̄=3.12; span: 9/16, Δ=+0.075, rank̄=2.06; history: 9/16, Δ=+0.092, rank̄=2.00 |
| lexical_only | verb | input: 14/16, Δ=+0.078, rank̄=1.12; ff: 14/16, Δ=+0.163, rank̄=1.38; last_raster: 1/16, Δ=-0.527, rank̄=4.00; span: 2/16, Δ=-0.526, rank̄=3.75; history: 6/16, Δ=-0.193, rank̄=2.81 |

### Нормированные минимально-парные расстояния

Средние расстояния по subject/verb contrast на held-out и reserved; для `same retrieval` указано количество пар с теми же filtered stimulus IDs. Последовательность колонок: native query, balanced lexical vector, выбранная query, input, FF, raster, span, history.

| Режим | Contrast | Same retrieval IDs | native q | balanced | chosen q | input | FF | raster | span | history |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native | subject | 8/8 | 0.000 | 0.613 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| native | verb | 0/8 | 0.817 | 0.618 | 0.817 | 0.566 | 1.031 | 1.311 | 1.031 | 1.059 |
| lexical_residual | subject | 8/8 | 0.000 | 0.613 | 0.326 | 0.329 | 0.259 | 0.780 | 0.735 | 0.735 |
| lexical_residual | verb | 0/8 | 0.817 | 0.618 | 0.764 | 0.486 | 0.908 | 0.973 | 0.999 | 1.047 |
| lexical_only | subject | 8/8 | 0.000 | 0.613 | 0.615 | 0.615 | 0.514 | 1.061 | 1.064 | 1.064 |
| lexical_only | verb | 0/8 | 0.817 | 0.618 | 0.623 | 0.375 | 0.727 | 1.124 | 1.060 | 1.085 |

### Интерпретация первого расхождения

- **Native, subject:** пары `I`/`We` имеют идентичные filtered retrieval IDs и нулевую query-distance. Поэтому главный отказ lexical preservation начинается до SNN — в отборе/взвешивании lexical context. Это согласуется с исходным source audit.
- **Lexical residual, subject:** выбранный query и input различаются, но train-only six-class probe правильно распознаёт subject лишь 4/14 на span/history (Native 2/14); качество нестабильно по seed. `lexical_only` как верхний диагностический контроль даёт 9/16 на span/history, но он не был выбран для генерации и не является deployment-кандидатом.
- **Verb:** в диагностике lexical-residual six-class target rank/accuracy — 13/16 на FF, но 6/16 на raster/span и 4/16 на history. Native: 13/16 на FF, 2/16 на raster/span и 6/16 на history. Значит значительная потеря различимости возникает при переходе от непрерывного FF к спайковому raster, а temporal history не сохраняет verb-класс надёжно. Pairwise расстояние может оставаться ненулевым, но этого недостаточно для обобщаемой шестиклассовой разделимости.
- **Decoder:** первый-step target margin улучшается у residual в среднем с −0.642 до −0.166 и rank с 2.71 до 2.64, но большинство target всё ещё не является argmax. После корректного subject token вербальная/временная binding ошибается; complete generation остаётся 0/16.

## Инженерное решение

**Не переносить query residual в production пока.** Лабораторный `lexical_residual` — полезный причинный кандидат: он восстанавливает субъектный сигнал downstream от CA3 и улучшает начало ответа на небольшом compositional наборе, сохраняя физическую подготовку и память. Но критерий useful free generation не пройден: 0/16 точных ответов, а первый токен неверен в 11/16 candidate примерах.

Следующий минимальный эксперимент должен удержать в неизменности retrieval и decoder vocabulary, а затем провести matched-pair tracing одной позиции по `balanced lexical VSA → input → FF → first-event raster → span/history → SLL six logits`: отдельно subject и verb, на обоих seed и во всех трёх prompt-family splits. Приоритет — выяснить, почему FF различает verb (13/16), а raster/history — нет, и почему `lexical_only` сохраняет больше subject-сигнала, чем residual. Менять кодирование/сборку токенного события допустимо только в disposable lab; не расширять W и не интегрировать Event Ledger до восстановления полного свободного продолжения.

## Provenance

- Input task archive SHA-256: `1169dab7579d7d068625eb2c1647f394a0087d302110372b0fe548476291be56`.
- Production pins checked: 12; model jobs completed: 14 (6 captures + 8 selected generations).
- Checkpoint load: none. Online `SLL.learn` / `Mesh.learn`: none. Learning changes: none. All markers are preserved, and raw traces/ledgers are included in evidence.
