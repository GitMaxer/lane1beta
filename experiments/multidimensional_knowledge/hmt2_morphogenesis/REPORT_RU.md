# HMT-2 — Adaptive Harmonic Morphogenesis & Neurochemical Resonance

**Статус:** opt-in research core, detached CPU qualification. База HMT-1: `33382acde4fa939c14cbcc735f21fd9a70aabfa2` в multidimensional. Никаких изменений main, Flat/Cortex/Mesh/SLL defaults, существующих чекпоинтов, весов W/Θ или действующего SLL.

## 1. Геометрия, которая может расти из опыта

HMT-1 жёстко назначал (1,16,47,90) каждому из 8 независимых SDR-модулей. HMT-2 допускает собственный спектр четырёх ортонормированных Fourier-плоскостей на модуль. Частота 1 — фиксированный адресный якорь; три остальных слота могут менять частоту. Формат остаётся ровно 64D. Отдельная версия геометрии имеет детерминированный SHA-256 идентификатор. Фиксированная конфигурация побитово совпадает с HMT-1 на проверенной CPU реализации. Все частоты 1..127 сохраняют точное циклическое действие на исходных адресах.

### Структурный поиск

Наблюдаем тройку канонических SDR sets (anchor,left,right); порядок ближнего и дальнего объекта определяется *точным пересечением адресов*, без метки класса/ответа. Нулевые source gaps считаются ties, а missing не является наблюдением. Для каждой частоты считаем направленный нормированный margin:

```
margin_f = sign(overlap(a,l)-overlap(a,r))
           * (||P_f(a-r)||² - ||P_f(a-l)||²)
           / (2*abs(overlap(a,l)-overlap(a,r)))
```

Сумма четырёх margins даёт критерий rank. В каждом модуле fit перебирает 3×123=369 локальных замен; не допускает потери уже правильных fit contrasts и защищает минимум 50% их margin (инженерный параметр). Кандидат выбирается только на fit. Validation должна показать строгий прирост числа правильных и удержать старые правильные margins; отдельная protected панель требует достаточного количества изначально правильных контрастов и такого же retention. Нет повторного поиска по rejection на validation. Дефолтный бюджет — до двух замен в разных модулях; один принятый структурный transaction на physical owner tick. Бюджет ранжируется по fit gain/mean margin/chemical drive, не held-out score. Это модель локального структурного допуска, а не утверждение измеренного расхода ATP.

Source IDs раздельны между fit/validation/protected; source-owner, latest observed tick и канонические snapshots включены в evidence SHA-256. Будущие наблюдения и другой owner отвергаются. Owner ID назначает вызывающий код (checkpoint/run identity), он не доказывает подлинность данных сам по себе.

## 2. Живой химический контур — исследовательская причинная гипотеза

Мост `capture_native_chemistry(owner, module_to_zone, owner_id=...)` читает реальный API `OrganismPhysiology.bundle()` и отдельные `zone_atp/zone_ado`. Для 16 зон G3 соответствие восьми микрозон задаётся явно, не угадывается. Глобальные ACh/NE/DA/HT/f_mod остаются глобальными наблюдениями, а не выдуманной локальной химией. Clock должен оставаться неизменным при съёме snapshot; caller держит исключительную паузу.

Приём нового события строго на следующий owner.tick и положительное elapsed milliseconds. Pre-event chemistry удерживается на интервале (не интегрируется вместе с нативной ODE). Вектор доступности `E_m=ATP_m*(1-Ado_m)`:

- ACh/NE/DA увеличивают коэффициент замешивания наблюдаемого источника, 5-HT ослабляет injection и увеличивает время удержания;
- NE и локальная доступность допускают точное наблюдаемое циклическое вращение только при awake и `E_m*NE/(1+NE) >= 0.05`. Недопуск не останавливает событие: request и отданный shift записываются отдельно;
- native f_mod (already DA/NE-dependent) и локальный chemical drive управляют только структурной пластичностью. Закрытый gate f_mod=0, depleted ATP, saturated Ado или sleep запрещают morphogenesis;
- активный sparse source, измеренное нулевое событие и отсутствие наблюдения — три разных состояния. В missing injection строго 0; в silent измеренное отсутствие сигнала может ослабить след. Angular alignment unavailable записывается None, не подменяется наблюдаемой метрикой.

Вычисление: `h'_m = (1-g_m) exp(-Δms/τ_m) R_m(h_m) + g_m source_m`.
`τ_m=(20+60*sat(HT))*(0.25+0.75*E_m)` ms; g использует явно заданные saturated concentrations, energy availability и угловой surprise. Коэффициенты инженерные, не биологическая калибровка. В текущей гипотезе ATP/Ado действуют через один продукт, ACh/NE имеют симметричные прямые коэффициенты injection, NE дополнительно управляет rotation. Это не доказательство независимых природных функций медиаторов.

`qualify_role_transport` переиспользует HMT-1 exact 5/5 source-address qualification, дополнительно связывая её с owner, source clock и evidence digest. Role ticket из будущего, другого owner, без активного измеренного события или неподтверждённым module не может выдать transport.

## 3. Транзакционная миграция частот без разрушения памяти

Новый Fourier-plane нельзя вычислить из старого 8D sketch. HMT-2 использует bounded source ledger:

1. Источник хранит канонические 8×5 uint8 addresses, source ID/tick, фактически исполненные scalar weights и накопленные discrete shifts.
2. Каждый последующий шаг умножает веса на ровно исполненную attenuation и прибавляет фактически разрешённый сдвиг.
3. При выселении старой записи остаётся верхняя оценка положительной omitted mass по каждой микрозоне; далее mass затухает той же attenuation (outward rounding).
4. Новую plane восстанавливаем из удержанных source terms. Остальные 31 из 32 planes (на один swap) копируются побитово.
5. Для omitted term из K=5 адресов норму одной Fourier-пары ограничивает `K*sqrt(2/256)`. Допуск миграции: `B_m = omitted_mass_m * K*sqrt(2/256) <= max_omitted_error`. По умолчанию бюджет **0**, т.е. требуется полная contributing history. Любой неподходящий блок отвергает всю транзакцию до записи.

Граница относится к аналитическому L2 в заменяемой плоскости при **тех же фактически исполненных gains и shifts**, а не к counterfactual chemistry trajectories, language retention или машинному FP error. После приближённой миграции pair bound отдельно переносится через attenuation. Журнал bounded по capacity (32 по умолчанию), Python objects/CPU arrays имеют дополнительную память и стоимость; это не измерение компактного GPU kernel. Нельзя мигрировать старый HMT-1 trace без исходного журнала. Начать HMT-2 можно на остановленном owner из нулевого поля.

## 4. Результаты (четыре seed: 73, 211, 997, 1229)

Аудит использует synthetic canonical SDR: fit/held/protected по 32 наблюдения, fresh alias 128 и independent random fresh 256 на seed. Коллизии специально построены из тех же quartets, которые невидимы фиксированному HMT-1; не выдавать это за природный язык.

| Проверка | Результат |
|---|---:|
| Fresh alias, фиксированный HMT-1 | 0/4096 |
| Fresh alias, max 2 swaps/seed | 896/4096, **896/896 в адаптированных блоках** |
| Fresh alias, max 8 swaps/seed | 1536/4096 |
| Локальные swaps при max 2 (все 32 кандидата) | 7 accepted / 20 retention rejected / 5 budget rejected |
| Independent random fresh, fixed → adaptive | 8112/8192 → 8113/8192 |
| Правильные random fresh контрасты, потерянные при адаптации | **13**, приобретено 14 |
| Контроль без held rank gain, /32 модуля | 0 принятых |
| Независимый random-world fit/held, /32 модуля | 0 принятых |
| Закрытый f_mod, /32 модуля | 0 принятых |
| Максимальная ошибка cyclic equivariance FP64 над 256 keys/seed | 3.61e-16 |
| Полный ledger replay, 96 modeled steps | max abs 3.47e-17 |
| Неизменные planes при 7 swaps | 121/121 bit exact |
| Оmitted L2 bound, 4-term ledger | 7/7 contained; max measured 0.0391, max analytic bound 0.1931 |
| Default zero-budget migration с потерянной историей | 4/4 отказа, rollback без мутации |
| После 500ms model gap, budget 1e-5 | 4/4 допущено; max bound 7.42e-8 |

Последний результат — забытая масса затухла, а не была бесплатно восстановлена. Независимые random fresh-regressions показывают, что finite protection не даёт универсального retention; неприемлемо автоматически заменять живую геометрию.

Химические интервенции при фиксированных исходном поле, геометрии и событии: все шесть концентрационных осей изменили результат на каждом seed (24/24). В ATP/Ado intervention только одна mapped микрозона менялась, остальные 7 — bit exact (8/8 локальных вмешательств). При NE=0 один запрошенный role shift=5 не был отдан (4/4), поле совпало с no-role контрольной веткой. В modeled trajectories зарегистрировано 36 закрытых transport requests из 288. Все это причинность *предлагаемого* вычисления, не эффект на реальных Cortex/Mesh spikes.

### Исполнение

- HMT-2: 11/11 выполняемых unit tests PASS, один actual PyTorch physiology capture SKIP.
- HMT-1 regression: 14/14 выполняемых PASS, один actual PyTorch encoder test SKIP.
- PyTorch отсутствует в текущем окружении; 0 native/G3 ticks, 0 language examples. Синтетические model steps не являются физическими native ticks.

## 5. Интеграционный путь

```python
from ziwago.core import adaptive_harmonic_morphogenesis as hmt2
# owner остановлен, карта зон и owner_id взяты из реального запуска:
geometry = hmt2.HarmonicGeometry.fixed()
chem = hmt2.capture_native_chemistry(flat.chemistry, module_to_zone,
                                    owner_id=owner_id)
state = hmt2.initial_resonance(geometry, chem, capacity=32)
# v1 capture, не меняет legacy w_proj:
table = flat.vsa_encoder.compile_harmonic_microzones(token_ids)
adaptive_coordinates = geometry.encode(table.bins)
```

Это seam для будущего native experiment, не замена `Flat.step`. Evidence acquisition from actual native source pairs, source-only clock/owner receipts, frozen receiver recalibration, matched random/fixed/block-only controls, free generation, EOS/retention, rollback и actual ATP/NE/ACh perturbations — следующий gate. GPU/T4 реализация требует device-resident packed ledger, без CPU копии в каждом горячем тике.

## Воспроизведение

Из корня репозитория:

```bash
python -m unittest discover -s tests -p test_adaptive_harmonic_morphogenesis.py -v
python -m unittest discover -s tests -p test_harmonic_microzones.py -v
python -m experiments.multidimensional_knowledge.hmt2_morphogenesis.audit
```

`receipt.json` содержит точные агрегаты, per-module reasons, evidence fingerprints, per-seed errors и local intervention receipts. Wall time зависит от машины; никаких заявлений об ускорении native runtime.

SYNARCH · 2026-12-31
