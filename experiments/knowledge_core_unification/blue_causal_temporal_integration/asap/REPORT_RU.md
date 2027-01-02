# BLUE — ASAP: причинная дополнительная полезность против штатного clock

Этот этап не меняет native runtime, lease/GOA, MESH, HKB или прежний ASAP. Реальный материал — **offline аудит уже исполненных 6 RACR role-window префиксов**, новый causal controller — только detached simulation. 0 новых Flat ticks; ни одной native action. Полные исходные native weights/checkpoint не запрашивались и не использовались.

## 1. Проверка реальных role-window receipts

`role_audit.py` повторно проверяет сохранённые `13271.json`, `13273.json`, `13279_bridge.json` из Blue role-window (точные source receipt SHA256 в `role_audit.json`). Не переисполняет физику. Сопоставляется тот же source/lease/revision/epoch/CA3/budget, exact address/role/page/field geometry hash, исходный вес, tick/zone, реальные first deliveries и неизменный first prefix. No-op observe даёт те же native output/MESH/score/feature/delivery counts, что обычный clock; только после этой проверки используем его инструментированный receipt как наблюдение обычного clock. Отдельно проверяется действительно положительная доза, не просто план. Bridge energy — только last actually observed, не будущее разрешение. В старых четырех aggregate receipts per-tick energy не сохранена: не реконструируем её по дозе.

| Реальное наблюдение | Число |
|---|---:|
| Assigned same/mixed lease queries | 6 |
| Все разрешённые роли уже положительно доставлены первой волной | 6/6 |
| Разрешённый непрочитанный role address | 0/6 |
| Continuation/control comparisons (unread/repeat/reverse + bridge) | 14 |
| Actual per-slot dose match при tolerance 5% | 14/14 |
| Max relative error measured dose | 7.93e-9 |
| Изменение score hash / content / native utility proof | 0 / 0 / 0 |
| New route over ordinary clock | 0 |
| Last observed energy available | 2/6 bridge cases |
| Native action | 0/6 |

Это важный **отрицательный** результат: первое физическое чтение уже покрывает все три exact leased roles, вторая волна может лишь повторять/переставлять реально допущенные сигналы. Покрытие не является доказательством пользы: no-new-unread и no-proven-benefit отражаются раздельно. Не утверждаем, что всякое повторение бесполезно; лишь эти конкретные controls ничего не изменили. Не выводим новый lease/authority из hash. Нет положительного semantic receiver и причинного content outcome, поэтому live ASAP не включается.

## 2. Causal gate — не просто utility vs STOP

`causal_gate.py` добавляет к прежнему foundation **двухуровневый тест причинной пользы**: полезность дополнительной операции должна превышать STOP за вычетом стоимости и отдельно обычный clock, repeat и sham при том же самом физическом бюджете. Реальная обычная последовательность — сильный контроль, а не вновь объявленный «новый сигнал».

В детерминированном синтетическом стенде одна первая волна стоит 4 условных slots; возможная дополнительная — ещё 4. Каждая route имеет собственный immutable address/role/zone/weight/source/lease/revision/epoch/geometry identity. Candidate не может менять weight или authority; сохраняется исходный план и выбирается либо перестановка уже запланированного адреса, либо замена одного слота другим **уже авторизованным** адресом при том же zone/weight/resource signature. Перед любым action проверяются clock, repeat, sham и candidate на одинаковую длительность, допустимость source/lease/revision/epoch и точное равенство synthetic dose по каждому слоту. Неактивная/неавторизованная/истощившая энергию route не форсируется. Если нет строгих matched controls — отказ, с отдельным счётчиком.

Simulator использует общую counterfactual noise и скрытую релевантную lane; расположение релевантной детерминированной роли по времени может влиять на пользу. Это намеренно action-sensitive искусственная модель, не доказанная физика. Наблюдаемые диагностические признаки коррелируют с релевантностью, но не содержат hidden lane, target или evaluator labels. Confidence proxy — synthetic score margins, **не требование промежуточного native decoder**; будущая физическая модель должна обучаться на независимых реальных predecode prefix observation features, с единственной итоговой SLL projection.

FIT regresses four marginal rewards (action–STOP-cost, action–clock, action–repeat, action–sham); reward = полные 2 content tokens + natural EOS и 0.2 доли contiguous correct prefix. Пустой EOS и coverage не вознаграждаются. CAL-R оценивает консервативную expected-residual correction по role и наблюдаемому difficulty stratum на двух независимых источниках, группируя альтернативные операции исходного query, затем применяет худшую mean−SE оценку. Это эмпирический lower estimate, не формальная гарантия при shift. Action разрешён только когда положительна нижняя оценка **всех четырех** сравнений. CAL-P независимо фиксирует confidence-protection и threshold, требует **0 индивидуальных потерь ранее правильных simple cases**, полное преимущество над paired controls и matched fixed с той же обученной rank policy, точный realized slot budget. Не выбираем параметр на HELD. Если CAL не прошёл, registered policy fallback single. Независимый HELD решает, выдержала ли политика строгую квалификацию; не включает native даже при успехе.

## 3. Синтетические результаты (не новые native physics)

8 независимых миров; каждый FIT 2 sources×160, CAL-R 2×128, CAL-P 2×96, HELD 2×96. Всего 1536 HELD queries/condition. Shift variants меняют наблюдаемые diagnostics, энергию или revocation на тех же HELD queries, не независимые дополнительные примеры. Все assigned queries входят в denominator. Paired clock/repeat/sham выполняются на **тех же** выбранных queries, с той же фактической synthetic dose; сильный fixed-depth same-controller заранее случайно назначает одну вторую волну в другом наборе queries до ровно реализованного slot budget. Поэтому paired dose equality точна, а cohort fixed-slot comparator не объявляется dose-identical (измерено отдельно). Числа работы — abstract slots, не Joules/FLOPs/native ticks.

CAL enabled **6/8** (в 2 fallback single). Зарегистрированная политика:

| Regime (1536 each) | Complete | Ordinary clock | Repeat | Sham | Matched fixed same-controller | Total slots, all continuation arms |
|---|---:|---:|---:|---:|---:|---:|
| nominal | **1029** | 893 | 903 | 919 | 964 | 7136 |
| scrambled diagnostics | 886 | 927 | 911 | 907 | 900 | 7240 |
| attenuated diagnostics | **956** | 903 | 909 | 910 | 919 | 6532 |
| low energy | 921 | 899 | 900 | 903 | 911 | 6348 |
| revoked lease | 898 | 898 | 898 | 898 | 898 | 6144 |

Single always 898/1536 at 6144 base slots. All 80 source-condition panels paired actual synthetic dose match exact, fixed extra slot count exact. Nominal extra dose 25.0493 (same selected queries, clock/repeat/sham) vs 24.2776 on independently sampled matched-fixed policy, ~3% difference not hidden. 

Nominal selected **248** queries. 186 confidence-protected, 375 controls physically unmatched/ineligible, 343 no incremental-benefit proof, 384 CAL-disabled. Among selected 114 keep the same clock coverage, 134 differ in coverage; 138 improve quality versus ordinary clock, 110 unchanged. Thus ordinary clock already has the role set in many cases, and **coverage does not classify usefulness**. Scrambled diagnostics: 274 actions, 41 cause actual harm versus ordinary clock, 233 no gain. Under low-energy 873 clock unavailable and 80 control unmatched (384 CAL disabled); only 51 actions. Revocation: all 1536 diagnostic-path attempts explicitly refuse, CAL-policy spends zero. 

**Strict gate FAIL.** Nominal CAL-policy loses 1/636 individually prior-correct simple cases, only 5/8 worlds independently satisfy all HELD criteria. Scramble 0/8 strict, attenuate 5/8, low energy 1/8; revocation correct safety refusal, not positive utility qualification. The nominal synthetic aggregate cannot override any simple retention loss. Strong source-disjoint calibration does not shield unknown change in relation between diagnostic proxy and usefulness. Do not select held thresholds and do not activate model in real organism. This is a conservative foundation, not progress in actual language generation.

For diagnostic-only all-world adaptive (including CAL-disabled, explicitly NOT activated): nominal1083 vs clock899, repeat916, sham931, fixed983 at7416 slots; loses1 prior-correct simple. It is not the registered policy and cannot be substituted for the preceding table. Complete per-source counts, refusal reasons, cost, paired-dose proof, strict gate and negative variants stored in compressed receipt and readable aggregate.

## 4. Reproducibility

Python 3.12.16 / NumPy 2.3.5, CPU only, no GPU or native allocation. 14 focused regression tests passed: source/lease/epoch/revision refusals, exact equal slot dose, mismatched controls, energy/cap refusal, no identical schedule, no proof stop, protected confidence/target permutation, source disjointness, individual retention gate, exact matched budget and offline actual route weight checks. Final compressed receipt recomputed from final implementation and matched earlier aggregate byte-for-byte after JSON decode.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v test_causal_gate.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python causal_gate.py --worlds 8 | xz -c > receipt.json.xz
python aggregate.py receipt.json.xz > aggregate.json
# Existing acquired-page role-window fixture receipts, not new physical tests:
python role_audit.py ../blue_role_window/13271.json ../blue_role_window/13273.json ../blue_role_window/13279_bridge.json > role_audit.json
```

Everything remains opt-in research. Live admission still requires exact restored qualified receiver including independent same-first/different lexical continuation+EOS, all actual route/lease and per-wave dose evidence, unchanged ordinary clock strong control, and strict causal simple/old-retention protection on independent sources. Neither synthetic CAL nor role delivery count grants native authority.
