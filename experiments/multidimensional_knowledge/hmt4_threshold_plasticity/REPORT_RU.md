# HMT-4 — Native Harmonic Neuroplasticity & Threshold-Adaptive Causal Learning

**Статус:** реализован опциональный native-backed исследовательский
оператор. Математические/синтетические проверки пройдены, native Flat/G3
qualification ещё не подтверждён локально (нет PyTorch). HMT-3 оставлен
как отдельный гладкий режим; изменение его native norm preflight лишь
согласует FP64-вычисление нормы с HMT-4. Основание: HMT-3
`04f1bbfe817f6565f7489a4067db6ccef1d57b44`.

HMT-4 не устанавливает новую штатную генерацию, не вносит target в
физический forward, не изменяет существующие synaptic matrices или
формат native checkpoint. Его пластичность — обучаемый локальный
коэффициент **гармонического** транспорта, который через существующий
receiver HMT-3 реально меняет input в опциональном native probe. Это не
доказательство изменения биологических синапсов, нативного качества
генерации или ускорения.

## 1. Threshold-adaptive acquisition

На текущем owner tick получаем действительный HMT-2 chemistry snapshot и
кандидат HMT-3. Используем 6 дискретных дробей от уже ограниченного
дифференциала δ: 1/32, 1/16, 1/8, 1/4, 1/2, 1. D(x)=x/(1+x).

Для плоскости p в модуле m:

- A = ATP_m (1 − Ado_m);
- C_chem = min(C_policy, A(0.5+0.5D(NE))(0.75+0.25D(ACh)));
- C_norm = min(1, max_relative_norm ||cue|| / ||δ||).

Допускается полный префикс исходной ladder, ограниченный обоими cap.
Awake/ATP/NE gates закрывают acquisition; меньше 3 уровней не запускаем.
Амплитуды подбираются **без labels/target**. На каждом допущенном уровне
выполняется HMT-3 base/sham/+δ/−δ на одном и том же точном native
runtime anchor. План работы 4 × levels × fixed dwell проверяется до
первого физического шага. При partial/failure нет usable evidence.
Это конечная дискретная выборка, не монотонный поиск истинного
биофизического порога и не обещание, что между образцами нет иных
переходов.

## 2. Causal event threshold

HMT-3 запрещает любые смены final-source topology для локального
гладкого directional credit. HMT-4 анализирует отдельный случай:

- actual event window: active zones, physical ticks, phase, vocab, base/sham,
  realized cue и полный rollback согласованы;
- baseline mapped zone экспонирована и не доставляет события в Mesh
  во всём окне; minus не меняет ни final-source tags, ни raw zone counts;
- plus добавляет конкретные mapped zone final-source cells только на
  месте silent (-1) или recurrent (-2); не забирает чужие зональные
  события, не удаляет имеющиеся доставки, не меняет route, phase или
  raw spike counts других зон;
- различаем spike-and-delivery onset (до воздействия raw spikes нет)
  и Mesh-delivery onset (raw spikes были, но не победили конкуренцию);
- target–worst-rival margin оценивается по всему зарегистрированному
  vocabulary после эксперимента. Требуется gain_plus >= min_gain
  (default 1e-4) и gain_minus <= protected_slack.

Нужны **измеренные** nonzero low (subthreshold), первый positive и
следующий higher witness. Последующие наблюдения не должны терять
доставленную поддержку, менять onset kind или первый event tick.
Left-censored, last-only, discontinuous, nonlocal, harmful,
ambiguous and eventless cases получают отдельный verdict.
No interpolation/extrapolation. Это — конечный причинный отклик
оператора на входе, не оценка градиента и не доказательство, что
только одна mapped cortical zone была медиатором влияния; плотный
receiver/chemistry может менять интенсивность в других местах даже
при совпадении raw counts и final-source tags.

## 3. Harmonic metaplasticity + durable engram

Состояние: 32 адресованных slot (8 × 4), пустой slot = 0. Для
активного slot — gain, корреспондирующий reference action, owner/receiver
identity, target provenance, evidence SHA, опыт и последний
consolidation tick. Реактивация выбирает не более **одной** плоскости,
никогда не суммирует независимо квалифицированные воздействия.

Чтобы обновить gain, нужны disjoint fit, held, protected (не менее
2 каждого) + fresh independent later confirmation. Все исходные probe
receipts заново оцениваются. Уникальные source IDs и runtime anchors,
прошлые физические окна, совпадающий зарегистрированный vocabulary,
provenance origin, один receiver/address, cosine >= 0.95 и norm ratio
<= 1.10 одновременно для harmonic pair и native differential.
Эти проверки обеспечивают раздельность записей, а не статистическую
независимость популяций/семейств контекстов.

Кандидат выбирается только из **общих измеренных и подтверждённых
амплитуд** fit/held/fresh и точных измерений protected. Защита
должна иметь реально доставленные зональные события в baseline и plus;
нулевые/eventless score не считаются retention. При изменении старого
gain каждый panel должен измерять также старый gain: рост требует
добавочного выигрыша, снижение — сохранения измеренной функции;
renewal повторно подтверждает действующий уровень. Выбирается
минимальная доступная амплитуда с выполненными условиями.

t_chem = max_gain_step × A × (0.25+0.75D(DA)) ×
(0.5+0.5D(f_mod)) × (1−0.5D(HT)).

Если f_mod/DA закрыты, asleep или недоступна энергетика — нет plasticity.
Переход разрешается только при |gain_new−gain_old| <= t_chem.
Это явная исследовательская metaplasticity hypothesis, не эмпирически
калиброванный биохимический коэффициент. Не уменьшаем шаг до
неизмеренного уровня; если бюджет не покрывает наблюдавшееся
значение, отказываем. На отказе возвращается тот же immutable state
и одинаковые before/after hashes. На успехе изменяется только один
slot, revision увеличивается, все другие slots сохраняются.

Перед новой target-free reactivation проверяются owner/projector/chart,
direction/norm coverage, source/tick freshness, age <= max_age_ticks,
наличие gain в новом metabolic amplitude budget. Результат
`candidate_for_reprobe` — это learnable local native cue candidate, не
автоматическое внедрение в production.

### Auditability

`export_engram_state` / `restore_engram_state` — маленький explicit
checksummed sidecar без изменения checkpoint schema.
`export_sweep_receipt` / `restore_sweep_receipt` — lossless raw
scores, source tags, activity, arms, chemistry, action, original policy,
без target. Target присоединяется отдельно при оценке.
SHA проверяет согласованность/целостность, не удостоверяет происхождение
произвольных данных Python. Нативный adapter требует actual Flat и
сам захватывает chemistry, SHA и raw Probe из HMT-3. Synthetic origin
не допускается к native consolidation/activation.

## 4. Native adapter

`ziwago/organism/harmonic_threshold_probe.py`:

- `collect_sweep`: actual Flat → HMT-3 → IntegratedOrganism/Cortex/
  Mesh/SLL, exact strict rollback across all 4×levels arms, labels absent;
- `consolidate_native`: capture actual later physiology, verify owner
  runtime before/after, commit only the separate single-plane state;
- `probe_engram`: target-free memory read and actual four-arm probe;
  `assess_engram_probe` attaches target afterwards; no single-trial
  consolidation.

Native test uses real small Flat with actual CompositionalVSABPEEncoder,
full fixed native dwell and explicit work budget; a controlled action is
for adapter testing, not proof of learned HMT-2 source. No required
positive result on random untrained network. GPU G3/coincidence/full
language/retention qualification is a separate gate.

## 5. Reproducible local measurements

Python 3.12, NumPy 2.3.5, 8 seeds (4,11,19,27,42,67,103,257).
Known synthetic transfer law over actual HMT receiver differential
and explicit event fixtures, **not native results**.

- 8/8 constructed helpful thresholds bracketed: low 0.0625,
  first positive 0.125, confirmation 0.25.
- 128/128 adverse/underdetermined sweeps produced no confirmed amplitude.
- 8/8 fresh positive consolidation, 8/8 economy consolidation.
- 64/64 adverse consolidation cases refused, same original state object
  and before/after identity. 24/24 readback negatives refused.
- 8/8 exact lossless receipt and 8/8 engram snapshot round trips.
- max realized differential absolute error = 1.387439967602544e-17.
- 0.125 → 0.0625: 50% amplitude reduction, squared cue-differential norm
  ratio 0.25 for fixed synthetic δ and preserved constructed margin.
  **Not measured ATP, speedup, or native energy savings.**
- Local unit tests HMT-4: 11 PASS / 1 SKIP; combined HMT-1/2/3/4:
  46 PASS / 4 SKIP, PyTorch missing. No native run claimed.

From repository root:

```bash
PYTHONPATH=.:tests OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_threshold_harmonic_plasticity.py -v
OPENBLAS_NUM_THREADS=1 python experiments/multidimensional_knowledge/hmt4_threshold_plasticity/audit.py
```

Machine receipt: `receipt.json`.
Native and detached tests explicitly separate.

## 6. Open gates

Need actual small Flat CPU HMT-1..4 verification with torch, then
native G3 16×1024/T4 chronology, naturally observed HMT-2 source histories,
native fit/held/protected corpora, eventless/sleep/route boundary diagnostics,
and independent free-language/retention checks. No production activation
until positive native proof. Four-arm runtime hashing/rollback are expensive:
use rare, bounded probes, not on every token. Persistent engrams currently
hold one direction/one amplitude per plane; multi-context engrams and
joint actions require separate evidence and cannot be inferred here.
