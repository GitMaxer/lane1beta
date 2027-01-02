# GOA B05 — последовательная адаптация по приобретённому свидетельству

**Главный результат:** настоящая обратная связь от предыдущего
измерения помогает назначать последующие запросы при независимых
ошибках источников. Эффект воспроизведён на свежей confirmation и
scale сериях, включая точный matched suffix control с одинаковым
первым запросом и тем же ансамблем дальнейших операторов.
При shared-cause ошибках эта же адаптация может уступать
статической или yoked стратегии.

**Решение: условное GO для дальнейшего исследования sequential
acquisition в independently observed stale world; HOLD для
универсального controller/default и нативной интеграции.**
Само приобретение новой информации полезнее, чем сложность
маршрутизатора; свежесть/причинная независимость источника
важнее красивого source-aware интерфейса.

## 1. Механизм

B05 использует тот же внешний симулированный relation sensor, что
B04: (context,subject,role,source), ответ value/absence, source
ID и declared root. A/B могут иметь общий lineage. Генератор
наблюдения и scorer видят скрытую истину; inference работает
с read-only ObservationWorld и measurement-only port, без gold,
truth, fixture flags. Новые значения изменяют только локальное
proposal, не authority или HKB; protected simple и predeclared old
дескрипторы по-прежнему полностью неизменны.

На каждом из **4 запросов** sequential controller получает
фактический результат предшествующего измерения и выбирает
следующие requested step/source:

- Недостающий причинный шаг приоритетнее чтения позднего
  guessed subject.
- Наблюдаемое расхождение с prior переориентирует поиск
  на проверку спорного шага другим root.
- При согласии проверка того же источника теряет приоритет.
- Учитываются FIT наблюдаемые availability/согласие, observed
  source lineage risk, текущая возможность завершить путь,
  оставшиеся шаги и budget.
- Root reliability калибруется только по observed agreement.
  Умножение ID не делает свидетельства независимыми.

Регрессионный тест создаёт два состояния с одним и тем же
запросом и одинаковым первым source: **agreement** и
**disagreement** приводят к различным следующим действиям;
в disagreement выбирается другой root для спорного шага.
Нет доступа к будущему результату или fixture label.

Новый sequential механизм — наблюдаемая causal value эвристика,
**не** обученная нейронная policy. FIT source agreement,
availability и выбор preplanned baseline обучаются на observed
data. Не приписывать качество эвристики автономному обучению.

## 2. Сильные контроли (одна admission, один бюджет)

- Fixed refine16 и null replay: исходный endpoint; null получает
  те же requested active tokens, но ни одного нового value.
- Open-loop того же controller: routing ledger не получает
  никаких фактических values, отсутствий или изменённых subject;
  только маскированные попытки запланированных source/index.
  Первый запрос точно совпадает. Actual proposal ledger всё ещё
  может использовать настоящие измерения. Изменение subject для
  запрошенного index допустимо, чтобы control не был бессмысленным
  чтением старого адреса.
- Сильный B04 static confidence: выбирает первый unresolved/last
  step и высококачественный доступный source с root diversity.
  Это sequential **правило**, но не новый risk/value controller.
- **Preplanned**: шесть заранее заданных 4-token шаблонов
  (frontier sweep/pair, last, late/frontier, risk pair, reverse),
  определены до получения измерений. Выбор global и
  input-stratified шаблона обучен на FIT observed audit endpoint,
  не hidden truth. При replay subject по-прежнему может
  уточняться реальным результатом, а requested tokens неизменны.
- Repeat same source/step.
- Exact quota random: 4 перестановки requested (step,source)
  внутри context/depth/round.
- **Exact whole-suffix yoke**: 4 перестановки полного suffix
  внутри context, depth, исходная cert prefix length/status,
  **тот же first action**. Это сильнее покадрового random:
  сохраняет целую последовательность оставшихся tokens и
  exact first request, меняя лишь соответствие дальнейших
  действий *собственному* измеренному состоянию.
  Корректность/hidden labels при выборке yoke не используются.
  Объём реально изменённых suffix записан отдельно.

Все внешние руки имеют одинаковые 4N requests внутри панели,
одно множество admitted query, одинаковый external pilot
и base16. Сопоставимость стоимости измерений, не обещание
равного CPU runtime/энергии.

FIT preplanned confirmation: 768 query с доступным observed
audit proxy (из min192 на мир), 18 432 реальных симулированных
training measurement requests, 23 входовых strata. Global
best frontier_sweep (proxy match 0,97001), stratum selector
выбрал frontier_sweep 18 раз, reverse_sweep 5.
На scale: 384 proxy query, 9 216 requests, 22 strata,
frontier_sweep 19, reverse_sweep 3. Высокое proxy match
не равняется истинности: FIT target взят из наблюдаемого
графа, и выбор ограничен покрытыми audit эпизодами.

## 3. Fresh confirmation

Seed 2027010247, 12 FIT +12 HELD +12 overt DRIFT,
400 сущностей/64D, 384 query/world. Каждая оценочная
популяция 4 608 query. FIT source pilot 6 912 requests,
каждый evaluated scenario pilot 6 912. Считаем endpoint
accuracy, не gain переименования proof в hypothesis.

| Scenario | Fixed/null | Sequential | Open-loop | Strong static | FIT preplanned | Global preplan | Repeat | Quota mean | Suffix yoke |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Current independent | 75,28% | **87,22%** | 80,23% | 86,98% | 86,35% | 86,39% | 79,77% | 82,71% | 86,72% |
| Current shared | 75,28% | 81,58% | 77,50% | 81,97% | 82,49% | 81,55% | 78,23% | 79,80% | **82,59%** |
| Stale fresh independent | 65,99% | **77,69%** | 70,29% | 77,04% | 75,89% | 76,43% | 69,27% | 72,28% | 76,39% |
| Stale fresh shared | 65,99% | 71,35% | 67,60% | 71,20% | 71,22% | 70,94% | 67,66% | 68,96% | **71,64%** |

### Самая важная часть — эффект истории при equal budget

| Sequential contrast | Δ accuracy (п.п.) | Миров лучше | 95% world-bootstrap CI |
|---|---:|---:|---|
| Current independent vs fixed | +11,936 | 12/12 | [+9,809; +13,976] |
| Current independent vs masked open-loop | +6,988 | 12/12 | [+5,447; +8,486] |
| Current independent vs exact quota | +4,508 | 12/12 | [+3,434; +5,523] |
| Current independent vs exact suffix | **+0,499** | 12/12 | [+0,293; +0,743] |
| Current independent vs strong static | +0,239 | 6/12, 2 ties | [−0,043; +0,543] |
| Current independent vs FIT preplan | +0,868 | 9/12, 2 ties | [+0,434; +1,280] |
| Stale independent vs fixed | +11,697 | 12/12 | [+8,681; +14,627] |
| Stale independent vs masked open-loop | +7,400 | 12/12 | [+5,360; +9,375] |
| Stale independent vs exact quota | +5,414 | 12/12 | [+3,961; +6,890] |
| Stale independent vs exact suffix | **+1,297** | 12/12 | [+0,808; +1,801] |
| Stale independent vs strong static | **+0,651** | 8/12, 3 ties | [+0,282; +1,042] |
| Stale independent vs FIT preplan | +1,801 | 11/12,1 tie | [+1,259; +2,322] |
| Current shared vs exact suffix | **−1,015** | 3/12 | [−1,514; −0,526] |
| Current shared vs strong static | **−0,391** | 3/12,1 tie | [−0,738; −0,043] |
| Stale shared vs exact suffix | −0,288 | 3/12,2 ties | [−0,673; +0,071] |

Преимущество над matched suffix существенно меньше
преимущества над open-loop. Это ожидаемо: matched suffix
сохраняет сильную последовательность действий и первый
запрос, только ломает часть соответствий собственной
истории. **Именно этот более строгий тест квалифицирует
условную полезность адаптации** в independent family.
В shared-cause family эффект обратный или неопределённый:
наблюдаемая уверенность вводит в заблуждение при общем
скрытом источнике ошибки.

### Насколько реально отличались следующие действия

| Scenario | Admitted | Route changed vs open-loop | Same first action | Actual altered suffix / total across 4 yokes |
|---|---:|---:|---:|---:|
| Current independent | 2456 | 2375 | 2456 | 3478/9824 |
| Current shared | 1828 | 1762 | 1828 | 2354/7312 |
| Stale independent | 2134 | 2061 | 2134 | 3199/8536 |
| Stale shared | 1261 | 1211 | 1261 | 1755/5044 |

Open-loop masks actual feedback; yoke меняет около 32–37%
целых suffix из-за совпадающих маршрутов и ограниченных
matched strata. Не утверждаем, что изменились все запросы.

### Коррекции, ошибки, цена

| Sequential | Current independent | Current shared | Stale independent | Stale shared |
|---|---:|---:|---:|---:|
| Exact acquisition requests | 9 824 | 7 312 | 8 536 | 5 044 |
| Measured values | 8 940 | 6 675 | 7 769 | 4 616 |
| Absent | 884 | 637 | 767 | 428 |
| Wrong→right | 616 | 445 | 589 | 348 |
| Right→wrong | 66 | 155 | 50 | 101 |
| Wrong changed proposals (включая wrong→wrong) | 117 | 222 | 150 | 201 |
| Incomplete proposal kept baseline | 179 | 119 | 185 | 89 |
| Repeated observation IDs | 0 | 0 | 0 | 0 |
| Extra planning geometry calls | 6590 | 4867 | 5998 | 3462 |
| Source metadata reads | 10619 | 7933 | 8853 | 5178 |

Base graph cost одинаков: 73 728 probes, 28 090 edge,
1 985 empty, 43 653 geometry, 15 155 index lookups.
Измерительный бюджет отдельный. Current independent
sequential local compute alone ~90 мкс/query vs strong
static ~51, FIT preplan ~49, global preplan ~42.
Stale independent ~80 vs ~44/40/38 мкс. Никакого
ускорения не заявляем: sequential controller стоит больше
CPU, несмотря на те же внешние requests. Реальная sensor
latency не измерялась.

1 166/1 166 simple и 924/924 protected-old query точно
исходный output и 0 новых requests для всех held arms.
Null replay ни разу не изменил baseline ответ. Старый
HKB не мутировал, изменения остаются proposal.

## 4. Fresh scale (1600 сущностей, 128D)

Seed 2027010248, 6/6/6 миров, 384 query/world,
2 304 query/population, 36 864 base probes, 3 456
FIT и 3 456 evaluation pilot requests.
Это fresh refit, не zero-shot.

| Scenario | Fixed/null | Sequential | Open-loop | Strong static | FIT preplan | Quota | Suffix |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current independent | 76,78% | **84,42%** | 80,86% | 84,16% | 83,90% | 81,45% | 84,05% |
| Current shared | 76,78% | 81,51% | 78,78% | 82,16% | 82,12% | 80,70% | **82,52%** |
| Stale independent | 67,10% | **77,04%** | 71,70% | 76,26% | 75,82% | 72,79% | 76,01% |
| Stale shared | 67,10% | **73,13%** | 69,27% | 72,87% | 72,74% | 70,90% | 73,03% |

Current independent vs suffix +0,369 п.п.,
CI [+0,022; +0,836], 3/6 wins, 1 tie.
Stale independent vs suffix +1,031 п.п.,
CI [+0,423; +1,671], 6/6 wins; vs strong static
+0,781 п.п., CI [+0,521; +1,042], 6/6 wins;
vs preplanned +1,215 п.п., CI [+0,911; +1,519], 6/6.
Current shared vs suffix **−1,009 п.п.**,
CI [−1,747; −0,304], 0 wins, 2 ties.
Stale shared vs suffix +0,109 п.п., CI
[−0,119; +0,423], не квалифицировано.

Current independent 4 784 requests, 206 fixes/30 regressions;
stale independent 4 316 requests, 251 fixes/22 regressions;
current shared 3 456, 174/65; stale shared 2 992,186/47.
1158/1196 current-independent и 1043/1079 stale-independent
routes differ from open loop; suffix changes 1698/4784,
1793/4316. 580/580 simple и 462/462 old exact.

**Паттерн повторился**: условный own-history gain при
независимых источниках, отрицательный при current shared,
stale shared неустойчив. Не force-promote adaptive как
универсальный лучший режим.

## 5. Adversarial indistinguishability и актуальность сведений

Новый paired stress: external sensor может быть столь же
устаревшим, как HKB. В `stale_channel_indistinguishable`
измерительный генератор продолжает наблюдать ровно
старую истину, а evaluator использует no-longer-current
скрытый мир (B03 8% swaps в selected primitive families).
Все observable graph, measurement, pilot, admission,
action и output hashes **точно совпадают** с
`current_independent`. Ни один флаг сценария не передан
controller.

- 12/12 confirmation worlds: exact action и observation
  hashes. Те же ответы теряют accuracy 87,22→75,80%;
  526 ранее правильных становятся неверными, из них
  109 изменённых proposals; policy не может увидеть это.
- 6/6 scale worlds: exact hashes, 84,42→73,05%;
  262 ранее правильных становятся неверными, из них
  39 изменённых proposals.
- Старая внешняя информация всё ещё помогает заполнить
  некоторые пропущенные прежние relations; поэтому
  accuracy выше fixed stale, но не восстанавливает
  скрыто изменившиеся facts. Нельзя считать любое внешнее
  наблюдение новым свидетельством текущего мира.

Posthoc matched admission comparison, **same evaluation
truth**, только пересечение observable admissions, exact
requests на руку; selection по eligibility не по target:

| Scenario | Common query | Requests/arm | Fixed | Fresh independent | Comparator |
|---|---:|---:|---:|---:|---:|
| Confirm stale fresh vs stale external | 2134 | 8536 | 60,03% | **85,29%** | 77,46% stale sensor |
| Scale stale fresh vs stale external | 1079 | 4316 | 64,41% | **85,63%** | 77,48% stale sensor |
| Confirm current independent vs shared | 1828 | 7312 | 70,24% | 92,29% | 86,11% shared |
| Confirm stale independent vs shared | 1261 | 5044 | 58,84% | 84,14% | 78,43% shared |
| Scale current independent vs shared | 800 | 3200 | 75,75% | 92,75% | 86,25% shared |
| Scale stale independent vs shared | 684 | 2736 | 64,62% | 86,84% | 80,85% shared |

Fresh vs stale same-truth mean world Δ:
confirmation +7,566 п.п., CI [+6,260; +8,845];
scale +7,610 п.п., CI [+6,009; +9,104].
Это **эффект актуальной новой информации**, отличимый
от эффекта адаптивной последовательности.

Shared/current marginal error probabilities те же, что
B04; joint cause меняется. Correlation penalty остаётся
при одинаковом admission и числе запросов. Главная
граница не в числе root IDs и не только в OOD.

## 6. OOD, ресурсы и направление

Confirm: graph guard допускает 46/48 normal contexts,
source gate 45/48 current independent; intersection43.
Channel-only OOD source guard отказывает 48/48,
graph shift graph guard отказывает48/48, exact fallback
и 0 новых requests после обязательного pilot. Scale:
source OOD 24/24 отказ, graph OOD 24/24 отказ.
Это крупные наблюдаемые shifts, не доказательство
обнаружения тонкой общей ошибки; indistinguishable stress
показывает предел.

**Практические выводы для GOA / ASAP:**

1. Сформировать отдельный контракт acquisition: *запрос*
   к новому source slot → физическое/внешнее наблюдение →
   происхождение, snapshot/time, actual observation ID →
   bounded proposal → только затем отдельная верификация
   и HKB observation authorization.
2. Статический first-unresolved/last + diversity — сильная
   доступная база. Sequential selection оправдан условно
   при подтверждённой independent stale ситуации; не
   расходовать сложный controller на каждый простой вопрос.
3. Подлинная свежесть сведений и причинная независимость
   дают больший эффект (~7,6 п.п. matched), чем сложная
   последовательность (~0,5–1,3 п.п. vs yoked).
4. Следующий исследовательский приоритет — отделить
   **новый мир** от **плохого источника**, проверять
   источник/время через независимые наблюдения, сохранять
   исходно правильные skills, а не только усреднённую
   accuracy. Shared cause может сделать обратную связь
   вредной; consensus не истина.
5. Все altered outputs — proposals, никакой новой HKB
   истины, native speech/readout, нейронной пластичности
   или нейроморфной эффективности в эксперименте не
   доказано. Никаких upstream изменений.

## Воспроизведение

Python 3.10+ / NumPy, detached CPU. Frozen B01/B02/B03/B04
snapshots locally included.

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_router_b05.py
OPENBLAS_NUM_THREADS=1 python router_b05.py --out confirm.json
OPENBLAS_NUM_THREADS=1 python router_b05.py --side 40 --dim 128 --queries 384 \
  --fit-worlds 6 --held-worlds 6 --drift-worlds 6 --seed 2027010248 --out scale.json
python paired_analysis.py
```

6/6 focused tests: actual next-action response to value
vs disagreement; measurement-only controller with truth
trap; preplan token invariance; same first and null;
exact suffix inventory; deterministic campaign with
protected/indistinguishable assertions. Source protocol
`PREREGISTERED.md`, `confirm.json`, `scale.json`,
posthoc `paired_analysis.json`, exact SHA256SUMS.

Deterministic digests without timing:
- confirm: `722698c8ef2070d27537679d0e8dd55f71e8f7fb951e55c8241536634151db59`
- scale: `240d8b2dfd493c6fe77bdb603aaba7fd6b16afcc281a51fb1f7c508601c1be95`

No GitHub/Kaggle publication. No HKB writes.
