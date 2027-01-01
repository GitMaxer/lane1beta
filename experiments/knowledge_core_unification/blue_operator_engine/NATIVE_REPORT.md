# Blue Operator Engine: настоящий нативный контур

## Статус и границы

Ни одного изменения производственного runtime или основной ветки. Временно
подключаем экспериментальный reader к отдельному свежему экземпляру Flat,
с реальными Cortex, CA3, Mesh, SLL и 50 257 токенами. CPU PyTorch 2.9.1;
CUDA недоступна. Хэши актуального HMT14 runtime (Git blob):
`flat.py = 7d4d69a8e5e44d7882ed2fc177b017af73b5f449`,
`integrated.py = 644ca0a5cdceb30d2744518e03688272de9d9a60`.
Blue 6bac45c, shared HMT14 1f7c2c9. Никакая внешняя модель не генерирует
ответ; три независимых скрытых ответа из двух токенов + нативный EOS,
без ограничения словаря. Источники семантических состояний синтетические;
геометрия входа строится из фактических BPE и SDR, границы трёх ролей
заданы автором учебной панели. Это не доказательство самостоятельно
возникшей языковой типизации или приобретения всей семантической системы
нейронным организмом. Candidate HKB reader — численный экспериментальный
sidecar, а не новая production HKB authority; отдельные контракты HKB
проверяются своими тестами. Native phasor plan — packed-real комплексная
арифметика перед физическим входом, не аппаратный spike-time phasor.

## Транспорт после CA3

`native_operator.py` реализует ограниченный эксперимент. Хранение
неизменяемого C-носителя (24+24+16), независимой ZAP и полного тензора
резонансов 8×3. Источник передаёт все 24 числа, а не класс argmax и не
целевой токен. Общий ортонормированный подъём в 64D, затем
`interact(x,z,.22)` (радиус сохраняется, угол одинаков для всех
непустых воздействий). Ветка pre внедряет сигнал в фактический CA3 cleanup;
ветка post — непосредственно перед `_transmit_temporal_vector` внутри
нативного `_language_token_components`, после выбора CA3-полюсов и
подготовительных/motor тактов, но до физического Cortex/Mesh/SLL.
Ветка post_sham использует одну независимую ортогональную ротацию того же
резонанса и тот же угол/норму; это **angle/norm sham, не whole-Gram sham**.
Factory-контракт не передаёт целевые token IDs во время чтения. Реальные
ATP/ADO читаются до резонанса; никакого вмешательства в химию внутри physical rollout; eval rollback
восстанавливает всё исходное состояние только для честного сравнения.

Все сравнения используют равные исходные состояние, seed, RNG, учебные
волны и модули (`spiking, hippocampus, dendritic, onset`), 2×128
cortex и штатное полное окно. Физические часы и каждый независимый
free-generation rollout проверены встроенным native probe (один beam,
raw argmax, естественный EOS, никаких recovery, n-gram, release adaptation
или online teacher). Каждый held-out read откатывает состояние владельца;
каждая ветка начинает с одинакового побитового digest, финальный rollback
также проверяется. Учет тренировочной и оценочной физики независим:
clock delta в каждом реально совершённом native шаге и внутренний ledger
сходятся. Стоимость читателя измерена отдельно от фактических окон/тактов
организма. Это CPU wall-time, не измерение аппаратной энергии.

## Первые строго нативные сравнения

### Negative/refusal 12131

Первоначальная версия использовала дополнительный экспериментальный
phase_split (предыдущий Blue), не являющийся обязательным свойством
операторного ядра. После 504 обучающих + 195 оценочных тактов stock
дало 9/18 первых токенов, 0/18 полных двухтокенных ответов,
18/18 EOS. На первом B-этапе сторонняя phase-проекция отказала с
`native forward/credit phase mismatch`. Полная попытка сохранена;
в число завершённых тактов включены только 699 подтверждённых в A,
не незавершённый B. Повторён весь дизайн без phase projection,
на **свежих** seed. Из этого отказа не делается вывод о причине
сбойной фазы.

### Seed 12137 — положение резонанса

Компактная учебная панель: 9 разных A-подсказок, 2 волны ×2 повторения;
6 B-подсказок, 1 волна ×2 повторения. Две BPE единицы ответа, EOS учится
нативно. После A 18 независимых free-generation случаев; после B 30:
9 старых перефразировок, 9 старых новых сочетаний, 6 новых перефразировок
и 6 новых сочетаний. После A все четыре ветки 0/18 exact, 18/18
immediate EOS, поэтому retention A→B не определён (знаменатель 0).

| После B, /30 | stock | pre CA3 | post CA3 | post sham |
|---|---:|---:|---:|---:|
| Правильный первый токен | 19 | 17 | 13 | 13 |
| Правильное двухтокенное продолжение | 15 | 17 | 9 | 12 |
| Exact + learned EOS + события | 12 | 17 | 9 | 12 |
| Learned EOS | 23 | 30 | 30 | 30 |
| Немедленный EOS | 0 | 0 | 0 | 3 |
| Завершённые фактические такты (A+B, train+eval) | 1213 | 1239 | 1177 | 1201 |

Итого 4 830 фактических тактов, exact rollback. Положение post восстановило
различимость **физического входа**, но не качество: в B нативные исходные
tuple CA3 уникальны 16/30, исходный post-mix первого токена 16/30,
а переданный в Cortex post-резонанс 30/30. То же 30/30 у sham.
Stock — 16/30; pre остаётся 16/30 очищенных CA3 tuple. Правильный
контрольный ответ у pre выше post (17 против 9), а post sham выше post
(12 против 9). Следовательно, нельзя считать устранение коллизии
достаточным для причинного прироста выражения. Из 21/30 правильной source-классификации HKB в post, 15 всё равно неверны в нативном ответе; в post sham с теми же 21/30 правильными source scores неверны 12. У обоих 5 групп очищенных CA3 с разными целевыми классами. Значит физическая различимость не равна выразимости.

### Seed 12143 — реальные операторы и управление

Одинаковый C-фрейм, одна ZAP-политика и четыре банка одинаковых 512D
коэффициентов на класс, установленные во **всех** ветках. План
`original` использует прежние local/product bridges; `tensor` —
TensorSketch пар и тройки; `phasor` — комплексное локальное преобразование
фазы с перестановками, зависящее от наблюдаемого партнёра; `hybrid` —
композиция статических локальных фазовых преобразований + signed sketch.
Ф. reader реализует настоящие page-проекции, только top3 страниц на
read. Плотная операция внутри выбранного моста не считается
событийно-разреженной просто из-за sparse ZAP; actual cost ledger разделяет
эти два уровня. HKB-модель обучается на FIT наблюдениях (A∪B для B; source rehearsal
честно присутствует), ZAP — на первой половине CAL, сильный фиксированный
план — на второй половине CAL. Нативный организм после A обучается
только на B, без A-реплея. Фиксированный критерий — максимальное число
верных CAL классов, при равенстве минимальная измеренная счетная работа;
для 12143 winner `phasor` (15/21 CAL в A, как original, но меньший
счетный cost; в B 18/28, как tensor, дешевле).

Селектор-получатель feedback выбирает план последовательно до токенного
шага, получает только scalar success **после** действительной native
предикции и supervised learning; доступ к скрытой метке/лексическому
ответу отсутствует при выборе. Sham детерминированно переставляет
utility доступных планов. История результата и нейрохимия независимы
от immutable h. Native selector не обновляется на held generation.
Фиксированные контроли имеют те же установленные банки и capacity
селектора; они не используют лишние банки при чтении.

| После B, /30 | original static | strong CAL fixed | adaptive | adaptive sham |
|---|---:|---:|---:|---:|
| Первый токен | 10 | 18 | 16 | 18 |
| Полное двухтокенное продолжение | 5 | 9 | 9 | 9 |
| Exact + learned EOS | 5 | 9 | 9 | 9 |
| Learned EOS | 30 | 30 | 30 | 30 |
| Новый context B, exact (6+6) | 0 | 0 | 3 | 0 |
| Удержание prior-correct | n/a | n/a | n/a | n/a |

После A все 0/18 exact, 18/18 immediate EOS. 4 712 физических тактов,
точный финальный rollback, все train/eval ledgers совпали. Adaptive
разнообразил действительно выбранные планы: в A 35 original,40 tensor,
19 phasor,14 hybrid; 31/108 успешных наблюдений по одному токену. Это
не лучше 34/108 наблюдений fixed. B-dataset после второй стадии
adaptive по полным ответам только сравнялся с strong fixed и sham.
Adaptive перераспределил успехи: B exact 3/12 (перефразировки 2/6, новые сочетания 1/6), у контролей 0/12. Это единичная польза для B, компенсированная меньшим A-after-B (6/18 против 9/18 fixed/sham); общий критерий преимущества не пройден. Следовательно, **нет основания интегрировать per-token adaptive как улучшение модели** без независимой проверки. Дополнительная локализация: в held 8/30 траекторий adaptive сменили план между токенами (sham 10/30), h не изменился ни разу, ZAP weights изменились во всех 30 продолжениях. Это не доказывает вред смены плана, но задаёт осмысленную абляцию с планом, стабильным на протяжении запроса.

Post-CA3 первое физическое представление снова 30/30 вместо 17/30
очищенных CA3 у всех четырех режимов; причина ошибок не только CA3
коллизии. На B-stage reader median µs: original 483, phasor 626,
adaptive 560, sham 682; реальное окно/такт median ms:
9.23 /9.21 /9.57 /9.47 (соседние процессы, сравнительный CPU сигнал,
не абсолютный energy benchmark).


## Реальная цена одного физического тика

Отдельный `native_operator_speed.py` (не full-language throughput): два
свежих владельца 12161/12163, 3 перемешанных повторения × 40 фактических
тактов ×5 режимов, первые 8 тактов каждой реплики исключены из timing.
Всего 1 200 настоящих тактов, точный rollback после каждого блока,
query transport из native BPE, время читателя включает реконструкцию
64D C, selector call и ZAP/HKB, а raw stock cue общий/предвычисленный.
Оба seed используют одну и ту же панель token IDs — это не source-disjoint
словарная проверка. Установленная память кандидата 73 072 байта
(50 816 source-reader банки включая Prepared, 4 176 общие операторы,
18 080 selector; общие QR/VSA, native weights и Python object overhead
не включены). Все кандидаты имеют те же установленные банки; минимальный
реальный fixed мог бы держать только один банк, поэтому это не заявление
о превосходстве адаптации при одинаковой *минимально используемой* памяти.

| Режим | reader µs 12161 | reader µs 12163 | полный физический тик + reader ms 12161 | 12163 |
|---|---:|---:|---:|---:|
| Stock | 6.1 | 6.8 | 8.159 | 10.599 |
| Original | 428.5 | 440.7 | 8.887 | 9.407 |
| Tensor | 455.5 | 563.1 | 8.387 | 9.591 |
| Phasor | 541.3 | 538.4 | 9.537 | 9.001 |
| Hybrid | 553.4 | 815.9 | 8.581 | 11.174 |

Разница отдельных полных тактов между конкурентами менее миллисекунды
нестабильна из-за scheduler/CPU contention. У читателя разница хорошо
видна, но счетный proxy (операции разного типа не равны по времени)
не воспроизводит latency. Например в 12143 median reader original484,
phasor647, tensor610, hybrid761 µs при proxy 1169/1137/5304/5356.
Следующий выбор по стоимости должен сохранить **жёсткий declared work
cap** и добавить отдельную статистическую preference, откалиброванную
до held. Не считать CPU latency proxy энергией или гарантией GPU.

Независимая latency calibration FIT на 12161 (до любого будущего
нативного теста): costs original .7743, tensor .8232, phasor .9782,
hybrid 1.0, нормированы к максимальному median read. Held 12163:
plan-median predictor median abs error 82.4 µs, nonnegative
robust primitive-only 84.6 µs, primitive+plan 83.4 µs. Ранг rho=.8
(и у count proxy также .8 на четырёх планах), сложная регрессия не
доказала преимуществ. Не меняли default cost. Снимки timing и source:
`native_evidence_speed_12161_12163.json.xz`,
`native_evidence_speed_source_12161_12163.json.xz`.
Source capture во время прогона (mtime файлов до launch), не
pre-run SHA receipt; сохранено отдельным экспериментом. См.
`latency_calibration_summary.json` для полного основного анализа.

## Независимый A3/B1 контроль — квалификация sequence-onset

Панель 12149/12157 заранее зафиксирована на A3/B1, так как A2 не
создала знаменатель для удержания. Это проверка чувствительности к дозе,
а не строгая репликация A2. Сравнение между двумя новыми seed имеет
одинаковые волны, планы (6 arms), процедуру выбора и бюджеты.
PreparedResonator bridge DAG: CAL-only parity относительно явных
нормированных feature+dot, top3, сильный измеренный dense64 backend,
нормировка g только внутри группы мостов с обратным умножением её
суммы (максимальная наблюдаемая FP64 погрешность ~10⁻¹⁶, не
заявляется побитовое равенство вещественного выхода). Сильный fixed
определяется на A-CAL и **не меняется в B**, phasor на обоих seed.
Sequence variant фиксирует план при реально наблюдаемом onset на весь
ответ, но ZAP пересчитывается на каждом физическом токене;
тренировочный reward только после реально наблюдённого EOS, strict
teacher-forced sequence success. Если EOS-обучение не состоялось,
неполный receipt отбрасывается без выдуманного reward.

Три A-волны ×2 повторения ×9 уроков и одна B-волна ×2 повторения ×6:
54 A +12 B lessons, 3 фактических supervised token reads на урок,
756+168=924 настоящих train ticks **в каждой ветке**. Все 12 веток
завершены, digest владельца восстановлен. В таблице A/18, B/30,
retained/prior-correct; полный правильный ответ означает два точных
токена, нативный learned EOS и отсутствие eventless решения.

| Вариант | A 12149 | B 12149 | retained | A 12157 | B 12157 | retained |
|---|---:|---:|---:|---:|---:|---:|
| Original static | 7 | 11 | 6/7 | 10 | 9 | 4/10 |
| Strong CAL fixed | 8 | 12 | 6/8 | 11 | 12 | 5/11 |
| Adaptive token | 7 | 14 | 6/7 | 11 | 11 | 6/11 |
| Adaptive token sham | 8 | 12 | 6/8 | 11 | 12 | 5/11 |
| **Adaptive sequence** | **8** | **13** | **7/8** | **12** | **15** | **7/12** |
| Adaptive sequence sham | 8 | 12 | 6/8 | 11 | 12 | 5/11 |

| Сумма двух seed | exact A/36 | exact B/60 | retained/prior correct | learned EOS/60 | new B complete/24 | B novel/12 |
|---|---:|---:|---:|---:|---:|---:|
| Original static | 17 | 20 | 10/17 | 49 | 5 | 2 |
| Strong CAL fixed | 19 | 24 | 11/19 | 60 | 10 | 4 |
| Adaptive token | 18 | 25 | 12/18 | 50 | 7 | 3 |
| Adaptive token sham | 19 | 24 | 11/19 | 60 | 10 | 4 |
| **Adaptive sequence** | **20** | **28** | **14/20** | **60** | **10** | **4** |
| Adaptive sequence sham | 19 | 24 | 11/19 | 60 | 10 | 4 |

Sequence-onset **превосходит strong fixed и обе sham по exact B и
абсолютному удержанию на обоих свежих seed**. Это локальная положительная
нативная квалификация, не универсальная семантическая ассимиляция.
Новые B сочетания не улучшены относительно strong fixed/shams: 10/24
вместе с перефразировками, novel 4/12. Прирост сосредоточен на
сохранении A и полноте продолжения. Adaptive token выбрал правильный
первый B токен 32/60 (sequence 30/60), но терял learned EOS и
event availability; complete 25 против 28.

Важный механизм: per-token adaptive менял оператор **внутри** 42/54 A
и 9/12 B уроков seed12149, 41/54 A и 5/12 B seed12157
(всего 83/108 A и 14/24 B). Sequence — 0 переключений во всех
уроках и held запросах, но непрерывные g-weights изменялись 30/30
продолжениях на обоих seed, h digest неизменен.
Sham training в этой конфигурации фактически коллапсировал к phasor,
хотя на held token-sham открывал другие планы; это не histogram-matched
контроль выбора, поэтому ниже подготовлен более строгий.
Наблюдаемый strict sequence reward редок: 2/54 и 8/54 A,
0/12 и 3/12 B. Поэтому выигрыш может быть обусловлен стабильностью
траектории, exploration и prior, а не только успешным научением
по редкому sequence reward. Следующий факторный тест разделяет эти
гипотезы.

Фактическая cumulative W applied projector delta path dose (не
конечная Евклидова разница): sequence 64.79189 против fixed 64.34644
(+0.69%) на 12149 и 62.63946 против 62.18314 (+0.73%) на 12157.
Физическая обучающая доза идентична 924/arm; на оценке число тактов
может различаться, поскольку actual content/termination различны.
Candidate RAM 73 072 bytes installed во всех ветках. Native
B-median reader sequence 584/671 µs, fixed 703/628 µs; whole physical
window/tick 9.30/9.68 ms, fixed 9.56/9.78; не заявляем стабильный
latency gain. Все сравнения имеют полный W/timing ledger в receipts.

### Контрфактический post-route на одном и том же обученном владельце

Seed12149, две обученные ветки, каждая 6 predeclared held cases,
same exact W/chemistry/clock, stock/post/angle-norm-sham read-only
with rollback. У всех 12 panel-case сравнений CA3 raw+cleaned tuple,
выбранные полюса и физические prep/motor такты **побитово совпали**
между тремя маршрутами. Actual first physical input и SHA полного
raw распределения 50 257 токенов различались в 6/6 vs stock и
6/6 vs sham в каждой из двух веток.

| Trained owner | stock exact/6 | post/6 | sham/6 | winner изменён post vs stock/sham |
|---|---:|---:|---:|---:|
| Adaptive token | 2 | 3 | 2 | 3/6, 3/6 |
| Adaptive sequence | 2 | 2 | 0 | 2/6, 5/6 |

Каждая панель 87+79+87=253 actual ticks, итого 506. Это причинная
проверка влияния резонанса на native physical distribution при
фиксированном состоянии, но маленький один seed и нет устойчивого
выигрыша над stock. В совокупности с ранним отрицательным pre/post
тестом нельзя считать post-CA3 автоматически лучшим архитектурным
маршрутом.

Итого новых A3 10 128 +9 630 =19 758 подтверждённых CPU ticks,
включая 506 same-owner causal. Нативный эксперимент на момент фиксации
(пилоты + A3, кроме отдельного speed) = **29 999 actual ticks**;
speed +1 200, вместе **31 199**. Незавершённые попытки B с отказом
не засчитывались.

## Факторная проверка 12167/12171 — границы sequence и latency

Два свежих независимых owner seeds, общая замороженная версия кода,
A3/B1, тот же native train budget 924 ticks/arm и source FIT/CAL/HELD.
Held B имеет 29 случаев на 12167 (один класс предоставил только один
eligible B-held вместо двух) и 30 на 12171; это заранее заданная
детерминированная source selection, одинаковая внутри seed, не
фильтрация по ответу. Добавили stable plan + per-token feedback как
факторный контроль, разделяющий устойчивость плана и delayed strict
sequence reward. Latency-sequence использует исключительно независимую
CPU calibration prior 12161, никакого retuning по held и одинаковый
declared static work cap 32 768 (не SLA latency). Strong fixed
прежний A-CAL выбор, не использует held accuracy.

| Вариант | A 12167 /18 | B /29 | retained | A 12171 /18 | B /30 | retained |
|---|---:|---:|---:|---:|---:|---:|
| Strong CAL fixed | 14 | 13 | 10/14 | 11 | 10 | 4/11 |
| Adaptive volatile token | 12 | 14 | 10/12 | 11 | 12 | 5/11 |
| Stable plan + token reward | 13 | 12 | 9/13 | 11 | 12 | 5/11 |
| Stable plan + strict sequence reward | 13 | 13 | 10/13 | 11 | 12 | 5/11 |
| Stable sequence + CPU latency prior | 12 | **15** | 10/12 | 11 | **6** | 5/11 |

| Сумма 2 новых seed | B exact /59 | retained/prior correct | learned EOS/59 | new B complete/23 | B novel/11 |
|---|---:|---:|---:|---:|---:|
| Strong CAL fixed | 23 | 14/25 | 57 | 6 | 2 |
| Adaptive volatile token | **26** | 15/23 | 59 | **7** | 3 |
| Stable token | 24 | 14/24 | 59 | 6 | 2 |
| Strict sequence | 25 | 15/24 | 59 | 6 | 2 |
| Latency-sequence | 21 | 15/23 | 59 | 4 | 2 |

Идентичная обучающая доза, W path dose в пределах примерно 1%
контроля. На новых seed volatile token даже немного выше stable strict
sequence по total, поэтому A3 superiority 12149/12157 не переносится
как универсальный закон. Stable token сам по себе не лучше volatile.
Дополнительная strict sequence reward не дала устойчивого causal
прироста относительно stable token в обоих seed. Latency calibration
помогла12167 (15 вместо13, reader median461 вместо603 µs), но
ухудшила12171 (6 вместо12, B new0; reader737 вместо605 µs), поэтому
**latency policy не включать по умолчанию**. Reader latency зависит
и от реального source/ZAP/plan контекста и CPU contention; простая
prior не гарантирует снижение.

### Same-owner plan-histogram-sham: причинная специфика выбора

Более сильная проверка, чем utility sham. Берём реальные onset
назначения планов из held read, детерминированно переставляем их
между query frames, сохраняя точную гистограмму. Ни native target,
ни expected label в этой перестановке нет. Same trained owner,
exact CA3/prep parity и selector/W/chemistry rollback. На запросах
с тем же планом output path должен быть детерминистически тем же;
на переставленных планах проверяем действительную physical input
и raw 50 257 logits. Plan-histogram не равна одинаковой сумме
per-token work (continuation может отличаться), это контролирует
распределение планов по запросам.

| Owner/arm | hist | изменено/всего | true exact | shuffled exact | shuffled physical ticks |
|---|---|---:|---:|---:|---:|
| 12167 sequence | phasor20, original9 | 18/29 | 13 | 12 | 388 |
| 12167 latency-sequence | original24, phasor5 | 10/29 | 15 | 14 | 412 |
| 12171 sequence | tensor18, original11, phasor1 | 24/30 | 12 | 12 | 436 |
| 12171 latency-sequence | одна ветка плана | отказ | 6 | n/a | 0 |

На **36/36 неизменённых plan assignments** бит-идентичны фактический
первый cortical input, full raw score hash и winner. Из 52 переставленных
в 48 фактический input и full score hash изменены, argmax изменён в 2/52.
True exact40/88 vs shuffled38/88. Это строгая причинная специфичность
операторного расчёта (не декоративный selector), но выигрыш в
конечных ответах мал, не универсален. Один collapsed single-plan
arm честно отказался от фиктивного shuffle.

12167 8 737 +12171 8 481 =17 218 actual physical ticks, включая
1 236 дополнительных matched-histogram shams. Полные receipts и
exact state restore. Shared frozen source
`native_evidence_source_12167.json.xz` содержит фактический код
обоих seed12167/12171; явный `native_operator_latency_run.py`
и source prior receipt позволяют повторить. Никаких изменений
основной runtime/branch.

## Воспроизводимость

Код `native_operator.py`, `native_operator_bank.py`, тест
`test_native_operator.py`, агрегатор `native_operator_summarize.py`.
Полностью lossless compressed JSON receipts:
`native_evidence_native_pilot_12131_refusal.json.xz`,
`native_evidence_native_pilot_12137.json.xz`,
`native_evidence_native_bank_12143.json.xz`.
В агрегаторе `native_evidence_summary.json` хранятся полные знаменатели,
reader/tick latency, маршруты, cost counters, W-dose, selector feedback,
unique raw/CA3/post hashes, статусы и exact rollback. Первые попытки
проведены при развивающейся operator-библиотеке; полные исходники
финального квалификационного прогона заморожены отдельным архивом
`native_evidence_source_12149_12157.json.xz` (SHA-256 каждого файла,
исходный UTF-8 текст). Они и текущая версия могут различаться в
оптимизациях, но никогда не смешиваются в одном численном сравнении.
Воспроизведение: распаковать исходники снимка в namespace
`experiments/knowledge_core_unification/blue_operator_engine/`, использовать
точный указанный runtime, BPE assets и неизменённые вспомогательные модули
Blue ZAP. Команда из корня:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m experiments.knowledge_core_unification.blue_operator_engine.native_operator_bank \
  --seed 12149 --assets /path/to/assets --out native_bank_12149.json \
  --a-waves 3 --arms static strong_fixed adaptive sham adaptive_seq sham_seq --causal
```

Seed 12157 тот же (без `--causal`). 10/10 контрактных тестов выполнено
через прямой Python harness (pytest не установлен в текущем окружении).
Тесты проверяют норму/угол и отказ при нулевом сигнале, immutable h,
реальный observer contract (не целевой ID на choose), post hook только
физического token path, prepared parity, delayed sequence feedback и
frozen held selector, отсутствие выдуманного reward при отсутствии
наблюдённого EOS, work cap и явную latency prior calibration, стабильный план с token-level
feedback и максимальную histogram-preserving перестановку. Эти unit-тесты сами не являются физическими
тактическими прогонами.

**Подтверждённый итог: 47 217 actual native CPU ticks
(10 241 ранних +19 758 A3 +17 218 factorial), плюс отдельные 1 200 speed-тактов.
Всего 48 417. Transport calibration отдельным отчётом и отдельным ledger.**
