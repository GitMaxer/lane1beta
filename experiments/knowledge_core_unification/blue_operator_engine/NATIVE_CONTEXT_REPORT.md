# Frozen context-CAL baseline и conservative native operator selection

## Предварительная регистрация

Два свежих независимых owner seeds **12189/12197**, A3/B1, те же
54+12 native lessons с двухтокенным ответом и наблюдаемым EOS.
Все варианты — post-CA3 route, полный нативный словарь 50 257,
exact owner state rollback. Никакой retuning по HELD.

Выраженная проблема предыдущего native сравнения: global best CAL fixed
не обязательно лучший доступный **контекстный** статический алгоритм,
а строгий sequence reward может быть слишком редким для выбора.
Поэтому усилен baseline: frozen A-CAL контекстный selector, обученный
на наблюдаемой source reliability, а не lexical answer IDs. Для
строгости source calibration reserve **четыре отдельные identities
object IDs 8–11**, нативные train и HELD prompt используют только
object IDs 0–7. Source gate CAL использует nonreserved identities;
source plan selection CAL использует reserved identities. Источники
FIT, gate CAL, select CAL, HELD разделены by keys, и plan calibration
идентичности не совпадают с native lessons/HELD. A contexts 0–2,
B context 3 не встречалась в A; static predictor заморожен в B.
Это строгий holdout identities для **plan calibration vs native**
(не утверждение, что вся source HKB memory не наблюдала этих identities:
source bank FIT имеет право наблюдать все source facts).

На prospective seeds до любого нативного прогона проверены размеры
source banks: reserved A-CAL 15 источников (контексты 5/4/6) на 12189,
12 (4/4/4) на12197. Balanced native FIT 9 A и6 B на обоих. На12189
B-held содержит только один eligible пример class2, поэтому
финальный native B panel 29, на12197 — 30; одинаково во всех arms.

## Плановый фиксированный контекстный оператор

ContextStaticModel обучается A-select-CAL наблюдениям source retrieval
reliability: correctness + .25 observed probability margin каждого
из четырёх source plans. Ridge λ=.5 на immutable h64 + intercept,
независимо от lexical codebook. A-CAL global fixed учитывает
дообученный source quality и deterministic declared work cost.
Context-static использует frozen predictor, cheap estimated cost,
nearest observed context/source support и margin; fallback global fixed
при недостатке support (context cosine<.75, source cosine<.30, margin<.02).
Exact контекстная идентичность отдельно регистрируется; похожий новый
контекст может быть геометрически supported без fit.
Никакой новый h, plan label или target не записывается в knowledge
frame при выборе. B source HKB может refit на наблюдаемых source FIT/CAL
A+B (source rehearsal как ранее); **плановый predictor в B не меняется**.

## Сравнение

- global_fixed — один A-CAL best plan, frozen;
- context_static — frozen context-dependent CAL plan, one per query;
- volatile_token — UCB per-token plan и feedback;
- ucb_sequence — one plan per query + strict observed sequence feedback;
- context_conservative — frozen context-static baseline + bounded support
  backed conservative selector (контекстный chart на последнем 16D
  поле immutable h, observed ATP/ADO, история, расход);
- context_conservative_sham — тот же baseline, evidence menu, bounded
  probes, но sham alternative intervals.

Все arms имеют установленные *оба* selector capacities + frozen
context model + все четыре source banks, одинаковый nominal capacity
и физическое время обучения; реально активные work/latency отдельно.
BaselineBackedSelector получает только действительный observed success
после проведения native sequence; интервалы — статистическая support
heuristic, не формальная гарантия безопасности. Неизвестный chart
в held не создаётся. Native sequence reward strict только после реально
наблюдённого EOS, неполное наблюдение abandon без выдуманного reward.

Опциональный same-owner true-vs-plan-histogram-sham на UCB sequence
и conservative сохраняет гистограмму фактических onset plans без
target labels, если есть ≥2 реально использованных plans. При
single-plan правильный отказ. Дополнительный диагностический read
не меняет native W, CAL predictor, selector, chemistry start state.
Exact CA3/prep parity на всех контрфактических маршрутах.

3/3 detached contract tests: unknown context fallback + immutable CAL
model, conservative delayed feedback and equal installed capacity
across control providers, actual builder factory identity-disjoint A-CAL
partition and frozen B reuse. Физические результаты ниже.

## Физические результаты (завершено)

Оба владельца exact rollback, реальные Flat ticks CPU: 12189 **9 732**,
12197 **10 076**, итого **19 808** (включая 432 same-owner ticks),
924 training ticks/arm и одинаковые фактические native lesson counts.
Установленная ёмкость на каждом seed ровно одинакова во всех arms:
103856/102224 bytes соответственно. Полный native vocabulary 50257,
проверены raw score receipts; actual clock ledger exact. Cumulative
readout delta norms (A+B) близки, но не принудительно равны: диапазон
61.509–62.170 на12189 и62.239–63.038 на12197. Не выдаём совпадение
числа тиков за точное совпадение пластичности.

| Arm | A complete /36 | B complete /59 | B first /59 | B native EOS /59 | Retained old/prior correct | New-context B /23 |
|---|---:|---:|---:|---:|---:|---:|
| global fixed |23|30|30|59|18/23|7|
| context static |23|30|30|59|18/23|7|
| volatile token |25|31|31|59|19/25|8|
| UCB sequence |25|31|35|51|19/25|8|
| context conservative |24|25|26|54|16/24|6|
| conservative sham |24|26|27|49|17/24|6|

**Frozen context model did not improve the strong static baseline.** It
selected original (seed12189) or phasor (12197) throughout native A/B.
12189 actual known-context support selected the same original;12197
uncertain-margin fallback selected phasor. Unseen B context used fallback.
The context CAL test is not a failed safety contract; no alternative
qualified. The conservative selector also never qualified a held override;
A exploration replaced 15/54 plans per arm and B 4/12 or3/12, with
no robust acquisition improvement. Conservative/sham differed in
training decisions, not held plan; hence equal held plans do **not**
prove equal learned physical W. Conservative B finished 15 vs sham17
on12189, 10 vs sham9 on12197, pooled25 vs26. EOS losses and forgetting
show why a held-onset safety check alone does not ensure training safety.

UCB sequence 12/29 vs fixed15 on12189, but19/30 vs15 on12197.
At12197 its histogram-matched same-owner sham also19/30; 18/18 changed
assignments changed actual first physical input and raw full score hash,
0/18 changed winner,12/12 unchanged assignments exact.
Other registered histogram panels correctly abstained for a single
held plan. Source selection changes propagate through physical network
but not necessarily into a better winner or complete answer.

No learned context policy or conservative default promoted; robust
frozen global fixed remains the reference. All positive and negative
observations kept in raw compressed receipts and exact pre-run source
archive. No GPU claim. Since all source panels share designed codebook
structure and source memory sees reserved identities, this is a strict
selector CAL→native identity separation, not unrestricted linguistic
out-of-domain generalization.
