# V625 — ограниченное water-filling обучение и расширение физических следов

**Итог:** adaptive waterfill улучшил по сравнению с V624 paired одновременно старые и новые ответы на двух seed (22/24 A, 7/36 B против 19/24 A, 5/36 B после mixed). На втором seed впервые появился новый правильный B. Расширение защищённого пространства с 26 до 52 физических следов НЕ улучшило удержание: 9/24 A и 6/36 B, включая 11 eventful immediate EOS A на seed 6093. Не разрешено к включению по умолчанию.

## 1. Модель и реализованные механизмы

На действительном scored CONTINUE-event выбранной SLL из полного native vocabulary 50 257 токенов: read x, target score s_y, текущее множество реальных content competitors (без EOS и target), d=(I−QQᵀ)x, k=||d||². До восьми сильнейших нарушителей margin 0.1, стабильный порядок по реальным scores. Максимальный незатронутый конкурент s_out тоже учитывается как фиксированное ограничение, а не игнорируется.

Для заданной желаемой границы μ решаем:
```
h_i = (μ+s_i−s_y)/k
a>=0, b_i>=0, a+b_i>=h_i
a >= (μ+s_out−s_y)/k
a<=A, b_i<=B_i
min a² + Σ b_i² <= g²
```
A,B_i — фактические направленные ограничения исходных радиусов столбцов, g — native gain, сохраняются фиксированные old raw scores. b_i=max(0,h_i−a); a определяется sorted active-set water filling (stationary a=Σ_active h_i/(1+|active|)) и ограничивается допустимым интервалом. Binary search максимизирует достижимый μ до 0.1. При вырожденном компоненте — no-write. EOS остаётся прежней отдельной локальной STOP/CONTINUE политикой, а не частью content бюджета. Все фактические updates проверены по native event receipts, cap, whole fixed old scores; транзакционное восстановление затронутых столбцов при нарушении. Вне реальных observed/acted-on competitors и teacher columns все веса неизменны. Нет inference filtering, whitelist, готовых ответов или принудительного EOS.

Независимый численный контроль (`validate_solver.py`, 128 детерминированных синтетических задач, SciPy SLSQP): 113 успешных статусов, 128 допустимых reference candidates; max абсолютное расхождение objective на допустимых 1.8803e-9, превышение constraint максимум 1.0001e-12. Это synthetic numerical reference, не строгий exact-real сертификат и не native benchmark.

Сравниваем четыре arm на обоих seed с одинаковой дозой и joint content gain: V624 paired; fixed uniform top-K≤8 с отдельными actual directional clips; cap-aware waterfill на 26 traces; waterfill на 52 traces. Последние 26 дополнительные **training-only** строки сформированы из 12 заранее объявленных train prompt paraphrases шести старых реальных фактов, с tokenized disjointness от 42 heldout prompts и оригинальных training/replay forms. Extra captures не учат, полностью восстанавливают owner; все arms стартуют с одной post-capture копии, только wide использует дополнительные строки. Ранг 26→52 из 516 на обоих seed, математическое свободное пространство 490→464. Сохраняются исходные six source B hippocampus-only (51 physical ticks, projector unchanged); старые A были acquired training-only fit V609, обучение B исключительно фактическими локальными SLL updates. Четыре B waves, затем один mixed A/B/explicit refusal wave. Все 42 heldout prompts 12 A,18 B,12 U неизвестных/неоднозначных; silence/EOS не отказ.

## 2. Нативное поведение

| Seed | Метод | A /12 B1 | A /12 B4 | B /18 B4 | U /12 B4 | A /12 mixed | B /18 mixed | U /12 mixed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 6091 | Paired | 12 | 12 | 0 | 0 | 12 | 5 | 0 |
| 6091 | Fixed K | 12 | 12 | 3 | 0 | 12 | 3 | 0 |
| 6091 | Waterfill | 12 | 12 | 3 | 0 | 12 | **6** | 0 |
| 6091 | Waterfill wide | 12 | 12 | 1 | 0 | 8 | 4 | 0 |
| 6093 | Paired | 12 | 12 | 0 | 0 | 7 | 0 | 0 |
| 6093 | Fixed K | 11 | 12 | 0 | 0 | 12 | 0 | 0 |
| 6093 | Waterfill | 12 | 12 | 0 | 0 | 10 | **1** | 0 |
| 6093 | Waterfill wide | 11 | 12 | 0 | 0 | 1 | 2 | 0 |

После B4 у всех 24/24 A, B соответственно 0/36, 3/36, 3/36 и 1/36. После mixed:
- paired 19/24 A, 5/36 B;
- fixed K 24/24 A, 3/36 B;
- waterfill **22/24 A, 7/36 B**, включая 1/18 на seed 6093, где до этого acquisition не проходил;
- wide 9/24 A, 6/36 B.
U 0/24 во всех arm. Waterfill улучшает aggregate A и B относительно прежней matched пары, но не полный критерий и не универсальная воспроизводимость. Fixed K сохраняет все старые ответы при меньшем B, следовательно, не доминируется по A. Wide не допускается. Paired полностью воспроизвёл прежние V624 final W hash, source-memory digest и все сохранённые результаты оценивания трёх этапов на каждом seed; full owner anchor разных запусков не совпадает. Парность гарантирована внутри V625.

## 3. Многоколоночная пластичность и точность предсказания margin

| Seed | Метод | Median actual content margin после mixed | Median active requested rivals | Достигли 0.1 снизу в mixed cumulative | Actual local column writes mixed cumulative |
|---|---|---:|---:|---:|---:|
| 6091 | Paired | -0.444 | 1 (max 1) | 0 | 210 |
| 6091 | Fixed K | -0.606 | 8 | 0 | 535 |
| 6091 | Waterfill | **-0.269** | 3 | 2 | 391 |
| 6091 | Wide | -0.306 | 3 | 2 | 385 |
| 6093 | Paired | -0.282 | 1 (max 1) | 2 | 217 |
| 6093 | Fixed K | -0.344 | 8 | 1 | 536 |
| 6093 | Waterfill | **-0.116** | 3 | 16 | 400 |
| 6093 | Wide | -0.151 | 3.5 | 17 | 408 |

Adaptive 791 против 1 071 записей fixed K (26.14% меньше), однако выше 427 paired (сравнение логического количества actual changed-column slots, не измерение ускорения/энергии). Adaptive keeps strongest outside competitor in constraint, достигает более высоких observed full content margins и 18 переходов через m=0.1 против 2 paired/1 fixed. На всех scored events с планом максимальная абсолютная ошибка прогнозируемого full after-margin относительно реально полученного ≤1.418e-6 (0 вне 1e-5). Это проверяет именно локальную модель, не перенос в свободную рекуррентную генерацию. Max actual rival columns K≤8; медианное requested число 3 на обоих seed adaptive, вместо 8 fixed.

## 4. Почему более широкий span не решил удержание

| Seed | Метод | A median EOS margin до mixed (B4) | A median first EOS margin после mixed | Eventful immediate EOS A после mixed |
|---|---|---:|---:|---:|
| 6091 | Paired | -0.8317 | -0.3777 | 0 |
| 6091 | Fixed | -0.5502 | -0.6085 | 0 |
| 6091 | Waterfill | -0.8154 | -0.4833 | 0 |
| 6091 | Wide | -0.5348 | -0.2170 | 3 |
| 6093 | Paired | -0.4979 | -0.1231 | 3 |
| 6093 | Fixed | -0.4226 | -0.2657 | 0 |
| 6093 | Waterfill | -0.5269 | -0.2120 | 2 |
| 6093 | Wide | -0.3970 | **+0.1598** | **11** |

Все это реальные первые raw scores свободной heldout generation, не тренировочная метрика. 11/12 A wide seed 6093 именно выбрали learned EOS при наличии events, а не молчание без событий. Сохранение более 2.6 млн старых fixed raw scores не гарантирует траекторию генерации: проблема всплывает после смешанного обучения с отказом. Пока неизвестно, виноваты ли сам U replay, общая доза B/A, порядок, общая EOS колонка, состояние физиологии или их взаимодействие. Требуется причинный ablation, а не дальнейшее слепое увеличение span.

## 5. Сертификаты и проверка

| Seed | Метод | Ранг | Max old raw-score drift финальной полной таблицы | Exact untouched cols |
|---|---|---:|---:|---:|
| 6091 | Paired | 26 | 2.254e-7 | 50 237 |
| 6091 | Fixed | 26 | 1.129e-7 | 50 231 |
| 6091 | Waterfill | 26 | 9.421e-8 | 50 237 |
| 6091 | Wide | 52 | 1.163e-7 | 50 237 |
| 6093 | Paired | 26 | 1.424e-7 | 50 237 |
| 6093 | Fixed | 26 | 9.468e-8 | 50 206 |
| 6093 | Waterfill | 26 | 2.009e-7 | 50 237 |
| 6093 | Wide | 52 | 8.804e-8 | 50 237 |

По 1 306 682 old fixed raw scores на base seed и 2 613 364 на wide seed сохранены в 2e-6 tolerance. Допустимое множество столбцов проверяется по фактическим teacher labels и наблюдаемым/изменённым real rival; неизменность всех остальных подтверждена. Source memory inventory/payload unchanged, exact owner rollback внутри seed. Шесть реальных archive (pre A 26×516, post-B A 26×516, wide 52×516 на обоих seed) проверены по байтам, feature/label digests, source W и физическим per-event receipts. `verify_results.py` строит `AGGREGATE.json` из сырых данных.

1008 heldout генераций по трём этапам восьми ветвей, 4 426 физических тиков replay, 1 100 scored updates, 3 082 фактических local changed-column slots; без повторного подсчёта B1/B4. 311 selected tests + 7 subtests passed, 1 warning на detached **main 7a30b5f**, gate CRITICALITY `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. Native replay executed on research runtime, not re-run on main's criticality change; production unchanged. [Научная основа, ограничения и preregistration](RESEARCH_NOTES.md). Не полный native suite, не G3/GPU/energy. Не допущено к production.

## 6. Следующее наиболее перспективное направление V626

**Причинно отделить acquisition от механизма отказа и shared termination в mixed replay.** Одинаковый snapshot после B4 waterfill; сравнить A+B-only mixed (без U), refusal-only, matched A/B/U общий бюджет с refusal-first vs refusal-last, и отдельный контроль EOS пластичности (freeze/inhibit/STOP selectively) при фактическом native credit. Контроль доза/число teacher visits, нулевая утечка heldout. Измерить first-event raw EOS margin, физические ticks, content margins, exact A/B, explicit U и исходные traces; восстановление отдельных столбцов как причинный probe, не генерационный обход. Если U специфически сдвигает EOS, проектировать контекстно-локальный termination credit либо безопасную rehearsal стратегию, а не слепое расширение protected span. При отсутствии U-специфического эффекта проверить A/B rehearse geometry/owner dynamics. Основной кандидат для дальнейшего исследования — base waterfill, параллельный fixed-K retention control.
