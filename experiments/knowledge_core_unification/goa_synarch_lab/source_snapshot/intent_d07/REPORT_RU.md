# D07 — квалификация намерения до выбора GOA operator
Отдельный маленький opt-in parser, не новый обучаемый router и не native learning. Вопрос: действительно ли геометрический сигнал определяет необходимую операцию, если задача ещё не задана? 
11 точных semantic contracts соответствуют текущему D01/D02 manifest: lookup, fixed typed path, count, factor blocks, selected witness, all expansion, strict clique, local k-plex hypothesis, global quasi-clique hypothesis, scoped chart rank, active observation plan. 
Caller сообщает только уже известные поля: explicit task tag (если есть), family, output objective, restriction, typed role arity, symmetric nonfunctional compatibility, available/invalid prerequisites. Наличие текущей геометрии, source access или sensor само по себе **не означает запрос** ранжирования или приобретения знания. Unknown task semantic не интерпретируется по cue. 
Qualification перечисляет все совместимые semantic tasks. Если один — проверяет prerequisites current source/scope, typed shape, explicit domains и budget; если полей нет, задаёт один минимальный необходимый field, не запускает computation. Если несколько — выбирает один неизвестный semantic field, минимизирующий наибольшую оставшуюся partition of candidates; не обещает универсальную минимальную последовательность вопросов вне этой конечной схемы. Противоречащий tag не заменяет другим. Stale/invalid request refuses. Даже qualified означает лишь достаточность формата и явно переданных caller prerequisites, а не authority/execution, actual HKB proof или permission. Actual downstream dispatch независимо проверяет current source and budget.

## Идентичные cue+graph, разные задачи
Две свежие панели seed2027010271/2027010272, 64 группы на панель (16× четыре families). В каждой один и тот же 64D FP32 cue и graph identity, одна и та же typed structure и availability, но разные пользовательские цели: typed role1 lookup/path; finite pattern count/blocks/selected/all; compatible subset clique/plex/quasi; candidate rank/active plan. Все задачи семьи встречаются ровно один раз в каждой группе; 176 целей на панель. 
Без explicit task objective один и тот же вход не содержит необходимой информации. Любой детерминированный geometry-only selector даёт одинаковый ответ всем задачам группы, максимум1 correct per group =64/176 (36.36%). Balanced family control реализует этот максимум, выбирая фиксированную первую задачу (не слабая попытка обучить ещё одну модель). Это теоретическая граница именно constructed alias fixture, не измерение нативной когнитивной способности; при иных реальных cue/context распределениях семантические закономерности возможны.
| Objective ambiguity | panel1 | panel2 |
|---|---:|---:|
| geometry-only exact task choice (upper bound within constructed aliases) | 64/176 | 64/176 |
| explicit task tag supplied by caller | 176/176,0 вопросов | 176/176,0 вопросов |
| guarded intent parser before clarification | все176 ambiguous | все176 ambiguous |
| guarded parser + one explicit simulated user answer | 176/176 | 176/176 |

Во всех ambiguous cases один вопрос достаточен, минимально возможен; например group restriction distinguishes strict/not-applicable, local missing-degree and global density. У typed role arity>1 path становится однозначным без вопроса, но role arity1 alone не различает desired slot vs path output. Это структурное распознавание уже сообщённых требований, не реконструкция скрытой цели.
Mean deterministic structural comparisons proxy per alias: explicit tag17.18, guard+clarification34.18 (примерно двойная обработка); нет дорогостоящего HKB/geometry/native вызова до ясной семантики.

## Fresh mixed partial requests
В тех же независимых панелях по176 mixed partial requests, но новые random disclosure masks: explicit tag, output field, structural field, или одна missing prerequisite. Shift чаще скрывает objective и prerequisites. 
| | обычная | shift |
|---|---:|---:|
| immediately qualified |119/176|87/176|
| exactly one clarification |57/176|89/176|
| after simulated user reply |176/176|176/176|
| mean structural comparisons |22.63|25.72|

Fully explicit tags63+30 protected with 0 questions; explicit task with missing prerequisite17+30 remained same semantic task (asked the missing field only); no override or fallback. Results after clarification are not model accuracy: the fixture supplies the requested user's answer explicitly. 
11 adversarial examples (contradictory task/output/family/restriction, invalid role structure, directed clique, stale chart/sensor/scope, invalid tag/field) refused, and two malformed field types refused in tests. No hidden target or cue used in qualifier. All outputs execution_permitted=False, authority_write_permitted=False.

## Вывод
**HOLD automatic semantic objective inference from geometry.** Строгое чтение, count, перечисление, гипотеза и активный запрос — объективно разные действия с разными гарантиями; обучение route preference не может восстановить отсутствующее намерение в неразличимом входе. Нативный организм в будущем может получить намерение из дополнительного контекста/обучения/рекуррентного запроса уточнения, но такая способность не доказана здесь.
Qualifier полезен как deterministic pre-dispatch guard: если уже есть точный semantic tag, он не даёт нового выигрыша и только валидирует prerequisites. Если request частичный, задаёт ровно необходимый уточняющий вопрос, прежде чем тратить compute или ошибочно утверждать более сильный результат. Адаптивный выбор между несколькими реализациями **одной** квалифицированной задачи остаётся отдельной оптимизацией (D04 внешний learned selector HOLD; actual Yellow internal strongest). 
8/8 тестов, all manifest tasks parity, no production authority/no mutation. 

## Reproduce
    OPENBLAS_NUM_THREADS=1 python intent_lab.py
    OPENBLAS_NUM_THREADS=1 python -m unittest -v test_intent_qualifier
    sha256sum -c SHA256SUMS

result.json deterministic synthetic cue+graph hashes and semantic traces. No upstream or Kaggle changes.
