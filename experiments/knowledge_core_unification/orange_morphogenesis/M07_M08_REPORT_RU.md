# M07–M08 — learned input scope, orientation and polarity

База Orange `7cdc62ab389d1c2b9bb7bdf1e96598f8661556b6`, sync Wave15A
`85c89ffaa4e5ab9a5a87ce99d39e29b1ee55727c`. Общие ExperienceCore,
RevisionMemory, sealed read и Program owner+epoch binding сохранены. Orange
source integrity, generated-output 4 MiB limit (input остаётся 64 KiB)
перенесены на общий код. Wave15 named 39/39 и Orange 14/14 после sync.

## M07 — обучаемый локальный оператор вместо только mention order

Wave15A: узкая structural mention задача на реальном GPT2 BPE + Flat
189/216 (2/3 seed gate), но 126/144 passive OOD ложных допусков. Это
отражает смешение порядка упоминания и роли. Ниже исследуется иной,
более строго размеченный authored grammar fixture: **ориентация роли** в
активной/пассивной конструкции, включая matched voice changes.

Native input components: оригинальные GPT2 BPE assets (оба SHA в JSON),
исходный ziwago tokenizer и CompositionalVSABPEEncoder, ровно конфигурация
Flat для 64D token views. Не создаётся Flat owner, нет физических тиков,
не меняются encoder micro-weights, projector, base bins и learn_updates.
Текст и ID нужны только генератору наблюдений и независимому oracle
позиций; модель получает 64D sequence views, labels fit/cal и source groups.
Все имена и глагольные семейства разнесены между partitions.

Обучаемый оператор определяет повторяемые численные landmarks по
межгрупповой поддержке (не по token IDs). Две сущности — каждая встречается
дважды — выделяются как четыре наблюдаемых повторяющихся views. Из fit
контраста учится marker границы двух clauses. В каждом gap между
упоминаниями выделяется ordered signature функциональных landmarks.
Квалифицируются только signatures с независимой fit/cal поддержкой,
нулём конфликтующих/unknown допусков в calibration. При отсутствии
поддержки отдельный оператор отказывает, не уничтожая остальные. Выход
кандидат: пары позиций, а не world identity или разрешение записи.

3 независимых seed 17731/17737/17749; 72 группы/seed (24 fit, 24 cal,
24 held), 144 не пересекающихся однотокенных имени на seed.
Грамматический контроль: **288/288** held role orientations верны, 0 ошибок,
360/360 known-negative scope controls отказаны. Bag landmarks даёт
тот же результат; полная lexical signature 0/288, длина gap 48/288.
Это доказательство пользы совместных function views в данной конструкции,
не превосходство order над bag и не универсальная семантика.

## M08 — сохранение места оператора относительно неизвестного содержания

При выкидывании всех незнакомых predicate views разные scope дают одинаковый
signature: `was not [VERB] by` (отрицание события) и `was [VERB] not by`
(отрицание agent constituent, например «... not by B but by someone else»).
Нельзя переводить второе в signed event fact.

Механизм `slots` заменяет каждый contiguous run неизвестных content views
на один анонимный слот `*`, оставляя относительный порядок function views:
`was not * by` != `was * not by`. Модель получает четыре наблюдаемых
типа (active/passive × affirmative/negated), learning/qualifying per clause,
а не global polarity. Никаких конкретных predicate IDs, names, semantic
labels в признаках, кроме численных наблюдений. Анонимный слот сам по себе
не добавляет смысловую информацию и не является learned neural operator.

3 новые seed 17759/17761/17773, 24 held groups × 16 combinations of
orientation/polarity × 3 seeds. Exact authored-role pairs и polarity:
| Arm | Held correct/1152 | Wrong | Unsupported scope admissions/216 |
|---|---:|---:|---:|
| ordered anonymous content slot | **1152** | 0 | 0 |
| ordered marker-only | 648 | 0 | 0 |
| bag marker-only | 648 | 0 | 0 |
| length-only | 48 | 0 | 0 |
| full lexical fingerprint | 0 | 0 | 0 |

504 дополнительных корректных held ответов благодаря сохранению
позиции относительно content. Два самостоятельных unit methods подтверждают
различение scope, полярность, отказ при source overlap и freeze входной
матрицы. Архив raw результатов содержит больше counters, включая per-clause.

## Критическая отрицательная проверка — semantic grounding всё ещё нужно

При лексически непривычных stative/progressive контрпримерах, имеющих
те же anonymous signatures (`resembled`, `was standing by`, `did not
resemble`, …), грамматическая квалификация ошибочно принимает M07 144/144
и M08 288/288 semantic OOD. При честном hard OOD в независимой calibration
все эти signatures теряют qualification: **0 known held**, 0 false
admissions в hard test. Не активировать это как автономный semantic
producer. Это выявляет точную границу: структура может обозначать
синтаксическую роль и знак, но факт и тип события требуют отдельной
source-qualified grounding/observation из обучаемого M. Не следует
маскировать отрицательный результат, увеличивая только dimension.
Также остаются multi-token имя, одноразовые упоминания, nesting,
неизвестные punctuation/auxiliaries и природный текст.

Следующий шаг: познавательный контур, который получает candidate scope
и отдельно заземляет predicate affordance из независимых наблюдений,
не приравнивая lexical signature к фактическому смыслу; неизведанный
predicate требует воздержания или наблюдения. Сопоставить с равной
информацией flat control и проверять M-only update при фиксированном
grammar Θ.

Reproduce:
```bash
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.orange_morphogenesis.test_scope_operator -v
python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_scope_operator --assets <GPT2-root> --out m07.json
python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_scope_polarity --assets <GPT2-root> --out m08.json
```
No native runtime activation, no decoder/physics claims.
