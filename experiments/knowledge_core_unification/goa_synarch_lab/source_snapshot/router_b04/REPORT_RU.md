# GOA B04 — приобретение нового независимого свидетельства

**Положительный результат по принципу active evidence acquisition.**
В синтетическом наблюдаемом мире реальные новые (в рамках симулятора)
измерения исправляют ответы, а не только понижают confidence старого
вывода. Эффект воспроизведён при свежих seeds и масштабировании.
Обучаемый/адаптивный выбор источника пока не имеет универсального
преимущества над сильным статическим acquisition. Общая коррелированная
ошибка ухудшает качество даже при номинально различных roots.

**Решение:** продолжать направление bounded external evidence acquisition
как явный интерфейс GOA. Не активировать default, не выдавать предложенный
ответ за приобретённый HKB факт, не заявлять нативную квалификацию.
Сильный простой статический acquisition остаётся обязательной базой.

## 1. Что проверено

В B03 существующее свидетельство не могло разрешить скрытую общую
ошибку источников. B04 намеренно добавляет **новый наблюдательный
канал**, а не ещё один проход по тем же HKB facts.

Симулированное наблюдение — запрос к relation slot:
`(context, subject, role, source)`. Реальный ответ симулятора
содержит только value или отсутствие, source ID, root, адрес и
observation ID. Скрытая текущая истина доступна **только генератору
измерений и независимому scoring**. Политика не получает флаги
сценария/ошибки/истины. Интерфейс inference — read-only
`ObservationWorld`, в котором нет gold/truth/drift/settings,
и measurement-only `MeasurementPort`, без открытого состояния
генератора. Детерминированные результаты до и после этой
изоляции совпадают.

Это **модель дискретного relation sensor**, не настоящее аппаратное
или физическое измерение организма. Один request = одна
смоделированная попытка получить наблюдение.

### Источники и причинность

4 источника A/B/C/D; A и B имеют общий lineage root. Повтор
того же source/slot детерминирован в пределах snapshot, поэтому
разные запросы к нему не считаются независимыми подтверждениями.
В paired independent-root режиме ошибки разделены между roots;
в shared-cause режиме используется один скрытый общий draw для
разных roots. У каждого source одинаковые marginal probabilities
доступности и ошибки в обоих семействах по формуле генератора.
Когда текущая истина отличается от старого графа, ошибочное
измерение может совпасть с прежним stale значением.

FIT источники оцениваются по availability и соглашению с
наблюдаемым direct/composed audit, не по hidden truth.
Graph OOD и channel OOD — отдельные nearest-neighbour
leave-one-world-out guards. Общий bounded pilot: 12 calibration
subjects ×3 roles ×4 contexts ×4 sources =576 запросов/мир.
Все стратегии на одной панели получают одинаковый pilot.

### Политика и ограничение цены

Исходный refine16 тот же для каждой руки. **Ровно 4 внешних
requests на каждый admitted novel complex query**; simple и
предварительно назначенные old descriptors не изменяются.
Old здесь — заранее выбранные каждый пятый запрос, не доказательство
удержания реально приобретённого нативного навыка.

Active выбирает, **какой causal step и какой источник**:
- сначала недостающий доступный causal frontier;
- противоречивый источник требует иного root;
- в известном пути учитывает наблюдаемую неопределённость,
  remaining depth и цену исправления последующих шагов;
- выбирает качественный по FIT источник с приоритетом ещё
  не использованного root.

Strong static: первый unresolved или последний step, выбор
лучших FIT confidence источников с root diversity.
Repeat: один и тот же исходный step/source всю квоту.
Exact quota random: 4 независимые перестановки **того же
массива requested (step-index,source)** внутри context+depth+round.
Субъект может изменяться на основании ранее полученного
измерения; запрошенный step/source и число requests сопоставимы.
Null replay воспроизводит active tokens, но канал не выдаёт
наблюдений. Это проверяет причинную полезность информации,
а не сам факт дополнительной обработки.

### Права на запись

Observed graph и baseline certificates неизменны. У
каждого query временный proposal ledger. При расхождении
известного значения требуется совпадение >=2 disjoint
declared roots; для неизвестного значения допускается один
достаточно высоко оценённый источник без противоречия,
но это всё ещё **proposal**, не fact. Нельзя считать
независимость source labels доказанной физической независимостью.

Изменённый endpoint выдаётся только если весь путь
обеспечен старым наблюдаемым prefix или принятыми новыми
измерениями. Геометрическая догадка может выбрать subject
для будущего запроса, но не закрывает доказательство.
Без нового свидетельства итог остаётся baseline. Никакого
authoritative HKB mutation или нового proof release.

## 2. Confirmation: 400 сущностей, 64D

Seed 2027010237, 12 FIT + 12 HELD +12 overt DRIFT миров,
384 запроса/мир. Каждая оценочная популяция 4 608 запросов.
Base: 73 728 probes на руку (27 824 edge, 2 022 empty,
43 882 geometry, 15 152 index reads в normal/stale).
FIT pilot 6 912 измерений, каждый HELD scenario pilot
также 6 912. Не считать pilot бесплатным.

В таблице **endpoint accuracy**, не utility понижения статуса.
Количество admitted внешних actions совпадает в пределах
каждого сценария, не обязательно между сценариями
(обратная связь channel OOD разная).

| Сценарий | Fixed/null | Active | Static confidence | Repeat same | Exact quota random mean |
|---|---:|---:|---:|---:|---:|
| Current, independent | 73,81% | 87,11% | **87,59%** | 78,78% | 81,36% |
| Current, shared cause | 73,81% | 81,75% | **82,27%** | 77,60% | 78,99% |
| Stale hidden, independent | 63,87% | **76,71%** | 76,35% | 67,49% | 70,34% |
| Stale hidden, shared cause | 63,87% | **71,18%** | 70,83% | 66,21% | 67,87% |
| Channel-only OOD | 63,87% | 63,87% | 63,87% | 63,87% | 63,87% |
| Overt graph drift | 47,85% | 47,85% | 47,85% | 47,85% | 47,85% |

**Причинный положительный эффект external evidence:**
current independent active 690 wrong→right, 77 right→wrong;
stale independent 650 wrong→right, 58 right→wrong.
Null replay при одинаковых active requested tokens
ровно ни одного изменения на всех панелях.
Accuracy gained не объясняется переименованием proof в hypothesis.

### Независимая статистика по мирам

| Контраст active | Δ accuracy (процентные пункты) | Миров лучше | 95% bootstrap CI по мирам |
|---|---:|---:|---|
| Current independent vs fixed | +13,303 | 12/12 | [+12,109; +14,453] |
| Current independent vs exact quota | +5,745 | 12/12 | [+4,899; +6,646] |
| Current independent vs strong static | **−0,477** | 4/12 | [−0,911; −0,043] |
| Current shared vs fixed | +7,943 | 12/12 | [+5,751; +10,069] |
| Current shared vs exact quota | +2,762 | 11/12 | [+1,524; +3,836] |
| Current shared vs strong static | **−0,521** | 2/12 | [−0,890; −0,152] |
| Stale independent vs fixed | +12,847 | 12/12 | [+10,612; +15,039] |
| Stale independent vs exact quota | +6,375 | 12/12 | [+5,127; +7,671] |
| Stale independent vs strong static | +0,369 | 7/12 | [−0,043; +0,825] |
| Stale shared vs fixed | +7,313 | 12/12 | [+5,165; +9,375] |
| Stale shared vs exact quota | +3,309 | 12/12 | [+2,208; +4,400] |
| Stale shared vs strong static | +0,347 | 6/12, 4 ties | [+0,065; +0,651] |

Active назначает запросы существенно лучше matched random и
repeat same. Но преимущество над сильной статической
стратегией зависит от состояния: при обычном мире static
лучше и дешевле локально; при скрытом stale active иногда
лучше. **Нельзя утверждать универсальную адаптивную победу.**

### Ошибки, отказы и стоимость

| Active | Current independent | Current shared | Stale independent | Stale shared |
|---|---:|---:|---:|---:|
| Accepted source+graph contexts /48 | 45 | 31 | 38 | 22 |
| Admitted novel complex queries | 2 600 | 1 803 | 2 184 | 1 297 |
| Exact requests | 10 400 | 7 212 | 8 736 | 5 188 |
| Actual values | 9 457 | 6 596 | 7 947 | 4 759 |
| Absence | 943 | 616 | 789 | 429 |
| Changed proposals | 889 | 724 | 848 | 588 |
| Correct changed proposal | 690 | 494 | 650 | 414 |
| Wrong changed proposal | 199 | 230 | 198 | 174 |
| Right→wrong regression | 77 | 128 | 58 | 77 |
| Incomplete proposal, kept baseline | 142 | 89 | 157 | 86 |
| Base abstention→final abstention | 654→200 | 654→338 | 654→299 | 654→452 |
| Repeated observation IDs | 35 | 6 | 24 | 6 |
| Extra planning geometry calls | 6 727 | 4 390 | 5 564 | 3 379 |
| Source metadata reads | 5 617 | 3 967 | 4 725 | 2 626 |

Wrong changed proposals включают wrong→wrong, right→wrong
выделено отдельно. Все изменённые ответы — proposals, ни
один не повышается до authoritative fact или proof. Не
интерпретировать уменьшение baseline false-proof после
override как приобретение доказанной истины.

Pilot+acquisition current independent: 6 912+10 400
смоделированных запросов; static и random имеют те же
requests. Base graph probes одинаковы независимо от
внешнего канала; дополнительных HKB graph lookups после
acquisition нет, только локальный временный ledger,
метаданные источника и геометрическое планирование.
Учитываем разные виды работы раздельно, не придумываем
общую аппаратную energy unit. Времена local computation
сохранены в JSON, не являются latency реального сенсора.
В current independent active получает больше values и
меньше повторных IDs, чем static (9 457 vs 8 824 values,
35 vs 412 повторов), но **меньше правильных ответов**
из-за назначения step и коррекции ошибочных proposals.
Это показывает, почему оптимизация числа наблюдаемых
ответов не равна оптимизации semantic utility.

1 160/1 160 simple, 924/924 protected-old descriptors
во всех normal/stale arms имеют ровно исходный output
и 0 новых requests.

### Совместная причинная ошибка при одинаковом admission

Чтобы избежать сравнения разного числа допущенных
контекстов, отдельно взят пересекающийся набор
admitted queries двух paired семейств (отбор по
наблюдаемому gate, не по target).

| Intersection | Queries | Requests на руку | Fixed | Independent active | Shared active |
|---|---:|---:|---:|---:|---:|
| Current | 1 748 | 6 992 | 63,56% | 90,68% | 84,90% |
| Stale | 1 178 | 4 712 | 53,14% | 84,21% | 78,95% |

Формула marginal error одинакова у обоих генераторов.
Evaluation-only независимый margin audit: 6 144
фиксированных attempts/source в каждом семействе;
availability совпала для каждой пары. Эмпирические
условные error rates независимого/shared генераторов:
A 12,22%/12,50%, B 12,65%/13,10%,
C 7,11%/7,50%, D 12,00%/13,27% (конечная выборка,
не exact rate equality). Отдельно 49 152 audit requests,
не часть рабочей политики и не использованы в FIT.
Различие joint causal structure существенно ухудшает
приобретение новой информации, несмотря на сходные
marginals и совпадающую стоимость.

## 3. Fresh scale (1 600 сущностей,128D)

Seed 2027010238, 6/6/6 миров, 384 query/world, в каждой
популяции 2 304 запроса. Base 36 864 probes, pilot 3 456.
Не zero-shot: FIT пересчитан на новой размерности.

| Сценарий | Fixed/null | Active | Static | Repeat | Quota random |
|---|---:|---:|---:|---:|---:|
| Current independent | 74,18% | 88,15% | 87,98% | 79,51% | 81,72% |
| Current shared | 74,18% | 82,86% | **83,68%** | 79,38% | 80,46% |
| Stale independent | 64,76% | **79,82%** | 79,08% | 69,23% | 72,24% |
| Stale shared | 64,76% | 74,18% | 73,96% | 68,01% | 70,28% |

Current independent Δ +13,976 п.п. vs fixed, +6,434
vs quota, оба 6/6 миров. Stale independent +15,061
vs fixed (6/6, CI [+13,411; +16,797]), +7,574
vs quota (6/6, CI [+6,456; +8,572]), +0,738
vs static (6/6, CI [+0,434; +1,085]).
При shared current static остаётся сильнее по point
estimate, stale shared Δ active-static +0,217 с CI,
пересекающим ноль. Нет универсальной победы.

Active requests current independent 4 784, shared 5 000;
stale independent 3 924, shared 3 844.
Stale independent 358 fixes, 11 regressions,
статический 342 fixes /12 regressions.
Stale shared 292 fixes, 75 regressions. Все 582 simple
и 462 predeclared old неизменны на всех normal/stale panels.

Paired admission intersection:
current 1 136 query, 4 544 requests/arm, fixed 64,52%,
independent92,78%, shared83,01%.
Stale 692 query, 2 768 requests/arm, fixed47,54%,
independent84,83%, shared79,19%.
Корреляционная проблема повторилась.

## 4. OOD и границы

Confirmation: channel-only OOD (availability×0,62;
ошибка +0,24), graph normal принят 48/48, source guard
отказал 48/48, активных внешних запросов 0 после pilot.
Overt graph drift: source guard допускает 40/48,
graph guard отказывает 48/48. В обеих ситуациях
**точный fallback** к исходному ответу; не восстановление
среды. Scale: 24/24 отказ channel shift и 24/24 graph
shift. Наблюдаемо сильные сдвиги, никакой гарантии
обнаружить тонкий коррелированный сбой.

Пилот agreement с observed graph может отказать и при
полезном новом источнике, не согласующемся со stale
authority. Это отражено в меньшем admission stale/shared.
Следующее исследование должно различать неисправный
sensor и новый действительный факт при причинном
независимом подтверждении, а не сводить несогласие
к плохому источнику. Избегать блокирования настоящего
обучения излишней консервативностью.

36 generated worlds confirmation, 18 scale; во всех
held+drift графовые hashes до/после неизменны. Ни
один proposal не записан в HKB. 7/7 регрессий прошли.

## 5. Следующее практическое направление

1. **Evidence acquisition — перспективнее ещё одного
   proof reread.** GOA должен уметь выбирать недостающий
   causal slot, просить новую информацию у внешнего
   наблюдателя и отделять её от старого factual store.
2. **Простая сильная acquisition policy первая.** First
   unresolved/last + FIT source diversity даёт почти
   весь эффект и в обычном мире превосходит active.
   Обучаемая активная политика требует большего сигнала
   полезности на действительно неочевидных causality tasks.
3. **Уточнить source reliability** через независимый
   measurement provenance, повтор при новом snapshot,
   отдельную причину общей ошибки, а не число IDs.
   Тестировать selection по prospective causal gain
   и защите исходно верных ответов (right→wrong остаётся).
4. **No automatic fact promotion.** HKB Ultimate должен
   получить отдельный protocol нового observation,
   независимого подтверждения и версии/причинного времени.
   B04 не доказывает safe writer, native learning или
   автономную память; информация пока proposal.

## Воспроизведение

Python 3.10+ / NumPy, CPU; B01/B02/B03 frozen copies included.
```bash
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_router_b04.py
OPENBLAS_NUM_THREADS=1 python router_b04.py --out confirm.json
OPENBLAS_NUM_THREADS=1 python router_b04.py --side 40 --dim 128 --queries 384 \
  --fit-worlds 6 --held-worlds 6 --drift-worlds 6 --seed 2027010238 --out scale.json
```

Source `router_b04.py`, prereg `PREREGISTERED.md`, test
`test_router_b04.py`, `confirm.json` / `scale.json` include
per-world counters, per-query correctness and paired
intersection. No GitHub/Kaggle changes.

Deterministic result digest without timing:
- confirm: `c93f0f5f461f9bdb64049b7c570cacf2cd794723e0ebb263930f7080403d5074`
- scale: `ed7ae3cf3dfbe224f234d5c7d30eebab725e3ce1896508116f4ba8c2435a22a2`
