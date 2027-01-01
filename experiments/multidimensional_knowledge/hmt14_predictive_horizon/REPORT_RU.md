# SYNARCH / HMT14 — Predictive Neuro-Metabolic Event Horizon & Source-Disjoint Credit Transport

Base `9584e9ed2b6f4da15cd5a29fa59b2d1e100c50dc` (HMT13,
[повторный проверенный native CI](https://github.com/GitMaxer/lane1beta/actions/runs/53070117309)).
Нативное дерево Wave21 `cadfc16ff6c8ab05f25287ca7455eddc26a9dc3e`.
Нативный пакет, trainer, checkpoints, HMT13 сохранены без изменений.
Opt-in исследовательский контур, CPU batch=1, без production enable.

## Проблема

HMT13: 896→512 actual paired ticks, 12/24→12/12 совпадений фаз
(отбор после реального baseline), сохранены 6 квалифицированных local
responses; 0 qualified skills. В новых формах role17 0/6 local response.
Все 5960 delivered cell occurrences воспроизводились algebraic Mesh
factorization с нулевой ошибкой FP32; наблюдаемая odd log-amplitude
почти полностью соответствовала router, а не изменению chemistry.
HMT13 не мог прогнозировать delivery до rehearsal. Кроме того,
`tests/test_v19_spiking_language.py:tiny_core` фиксирует seed=19
внутри конструкторов, поэтому просто менять torch.manual_seed
недостаточно для независимой проверки.

## Архитектура

1. **Pre-event physical snapshot**: 20 bounded features из ТЕКУЩЕГО
   source boundary (local/recurrent Mesh energy, zone/spike activity,
   ATP/ADO и их изменения, ACh/NE/DA/HT, f_mod, actual FP32 action ladder,
   harmonic plane relative phase cos/sin, executed resonance coordinates).
   Модульные harmonic plane coordinates сохраняют geometry вместо
   flattened 64D cosine. Token IDs, seed, score, target, future
   frames не являются координатами предиктора.
2. **Factorized hazard atlas**: на каждом из восьми будущих тиков
   оцениваются взаимоисключающие admissible non-delivery (N), delivery
   (E), chemistry-blocked (B). Локальное kernel-взвешивание
   `w = exp(-2 * mean(((x-x_j)/scale)^2))`, два псевдонаблюдения
   marginal prior, min scale=.15; прогноз физического события, а не
   ответов или LLM. Это простой conditional probability model,
   не fit всей физиологии и не distribution-free guarantee.
3. **Empirical selective calibration**: отдельные owner/fingerprint/form
   splits. Fixed grid .45/.55/.65/.75; >=4 admissible calendars,
   >=2 distinct calibration owners, empirical match >=.75 и support>=2.
   Максимизировать покрытие затем accuracy и threshold. Отказ при
   недостатке данных. До двух matched pairs с distinct preceding
   non-delivery controls; максимизировать число qualified pairs и
   worst marginal probability (не joint probability всего календаря).
   Если calibration refused: заранее заданный .25 shadow threshold,
   только диагностика, никогда causal credit admission.
4. **Exact precommit**: immutable ticket binds snapshot, model,
   calibration, calendar, probabilities, support. Source-only
   computation BEFORE future owner tick, no rehearsal. Для diagnostic
   held execution signed 12 arms выполняются ДО baseline/sham,
   которые используются только как witnesses. No retries, no score
   selection, exact outer cue, actual integrated native mesh, exact
   source/geometry/chemistry/topology, FP32 dose cap, 112 physical
   ticks/full experiment, 8/tick witness if no signed. Не утверждаем
   online production speedup: в лаборатории witnesses необходимы.
5. **Protected neuro-metabolic credit**: все пороги HMT13 + worst
   availability loss `max_z,t(ATP*(1-ADO)_base - ATP*(1-ADO)_arm)`
   <= .02 и native threshold minimum. Проверить signed directional
   readout на зарегистрированном h=7, target объявлен до всех probes
   и никогда не участвует в prediction. No update, no engram write.
   Admitted status максимум source-disjoint hypothesis; панель требует
   >=2 независимых held owners с гипотезами. Порог .02 выбран
   заранее как research safety cap, не оптимизирован и не биологическая
   константа. Метаболическая причинная медиация ещё не доказана.

## Registered native protocol

- Fresh actual Flat 2×32, vocab 9, real shared canonical VSA seed42.
- Fit cortex seeds 19,23,29; calibration 31,37; held 41,43.
  Реальные компоненты Cortex/SLL/SON/readout и temporal generators
  получают явный seed. Measured fingerprint native feedforward,
  Mesh contacts+weights и SLL projector; не seed labels.
- Формы (source, initial) разделены по circular offset:
  fit {1,2,3,4}, calibration {5,6}, held {0,7}.
  Warmup также использует только свой split. Это ordered-form
  generalization, не независимый словарь, не обученная естественная речь.
- 8 warmup ticks + все формы каждого split/owner; на каждом ready
  HMT10/HMT12 plane один actual baseline witness. All readiness
  refusals recorded. Fit/calibration cannot run signed arms.
- Held prediction frozen first, up to 2 signed diagnostics/owner
  (regardless of outcome; unqualified ticket only shadow);
  all other ready held rows actual baseline audit. Compare to
  fit marginal prior, historical fixed schedule, retrospective HMT13
  oracle; Brier, coverage, matched, signed quality, reserve, skills.
- Strict checkpoint/weight rollback after each measured source.
  Raw verifier re-fits predictor, checks split disjointness and actual
  physical frames, replays frozen ticket and metrics independently of
  cached conclusions. Does not rebuild the original owner or prove
  chronological order from raw JSON alone.

## Local contracts

Five test groups: known structured synthetic law, leakage & duplicate
identity, calibration failure & OOD, schedule collisions, physical
snapshot & protected-credit refusals. Native dependencies unavailable
locally; actual CPU CI is separate. Synthetic results are protocol
tests, not scientific Flat outcomes.

## Native CPU qualification — PASS (01.01.2027)

Executed commit `64797714509e62dbf81063e4ff859ceb521b350b`.
[HMT14 Predictive Horizon, run 53071111686](https://github.com/GitMaxer/lane1beta/actions/runs/53071111686):
все шаги SUCCESS, включая 5/5 original unit contracts, actual
independent-owner campaign, strict raw physical re-fit and verifier.
[Artifact 18374236854](https://github.com/GitMaxer/lane1beta/actions/runs/53071111686/artifacts/18374236854)
скачан и проверен: ZIP 2 945 540 bytes, SHA256
`0ddac7a59c6fa4a5a682ee062dbb4dde92b42015355e8147d4928422a0493e5e`;
JSON 12 216 764 bytes, SHA256
`04d791b7845a0512fb543652847acb673291abb40ca87e506d702e561af2546b`.
Model `73a57f52f4cee8019a674d96d2072135faf69c684d154c8be7c3a1b499354026`,
calibration `4b86808eceea5970cf96484e43b86264b94f315e728b87b299f0cecb9b8df1c7`.

| Split | Actual seeds | Observed ready forms | Physical probe ticks |
|---|---|---:|---:|
| Fit | 19,23,29 | 29 | 232 |
| Calibration | 31,37 | 10 | 80 |
| Held | 41,43 | 10 | 496 |
| Total | 7 distinct weight fingerprints | 49 | 808 |

160 candidate forms, 56 warmup source ticks, 216 source ticks, 808 actual
probe frames = 1024 physical ticks in registered campaign; 49/49 raw witness
records, 10/10 held predictions reconstructed, 4/4 signed experiments,
7/7 owner rollback. 111 no-ready boundaries retained in receipt. No
trained skills or native parameter updates. 392 future physical labels:
183 admissible non-delivery, 104 admissible delivery, 105 blocked.

### Sealed calibration and held-out event prediction

| Confidence threshold | Issued (calibration) | Matches | Owners |
|---|---:|---:|---:|
| .45 | 10 | 5 | 2 |
| .55 | 10 | 6 | 2 |
| .65 | 5 | 4 | 2 |
| .75 | 0 | 0 | 0 |

Selected .65 by preregistered rules (4/5=80%, NOT confidence guarantee).
Held: 8/10 admitted, 6/8 matched (75% conditional accuracy, 60% of all
ready inputs), two abstentions. Historical fixed 2-pulse matched 4/10;
prior-only with same threshold issued 0/10; retrospective HMT13 oracle
ready 7/10. Mean multiclass Brier .51426684 vs marginal .58994141
(12.8275% relative decrease). No target scores or future frames used
to choose the held forecast. **Do not infer universal generalization**:
10 observations, only five distinct held forms repeated across two
held seeds, shared dictionary, synthetic role laws, correlated within
owner; no new vocabulary or trained checkpoints.

Important equal-exposure **post-hoc comparator** (NOT registered tuning):
all eight issued calendars happened to be the same (early=2, aligned=3).
Plain single-pulse (2,3) on all ten matches 6/10, same total number of
hits; the conditional model refused two of the other windows.
The historic 2-pulse comparator had more conjunctive constraints and
was not dose-count equivalent. Brier reduction and selective admission
are genuine pilot measurements; new adaptive timing superiority over
simple (2,3) is NOT established. In probe windows 19 (both held seeds),
forecast incorrectly admitted even though all eight actual future
ticks were chemically blocked. Window22 seed41 has late delivery+7
(oracle ready), not predicted; seed43 silent, correctly abstained.

### Actual signed credit, not a surrogate model result

Predeclared first two issued boundaries per held owner (4 total,
no selection by observed outcomes), all four physically matched.
Signed branches executed before control witness. 24/24 phase-level
topology exact and chemistry admissible, 12/12 aligned contrasts
failed `nonlocal_zonal_amplitude`. Full local odd-energy .032168–.267616
(vs needed .5); max target margin gain 1.623202e-5 (minimum 1e-4);
0/4 qualified hypotheses; 0 qualified skill writes. Worst
availability loss =0.0 on tested signed arms; minimum target
availability ~.90944. Not evidence of causal metabolic plasticity.
No signed experiment at the two unanticipated chemically blocked
boundaries: first-two diagnostic budget already exhausted.
This separates the two bottlenecks: forecast chemical headroom and
isolate genuinely localized causal signal after delivery.

Exploratory physical source diagnosis (not re-used for admission):
current chemistry cap minus high ladder fraction at correct
first three windows: +.05485/.02364, +.01714/.01717, +.01074/.01083
for owners41/43. At both entirely blocked future windows19 still
positive +.00454/+ .00462 at current source! Merely testing current
ATP/ADO is insufficient; forecast future resource trajectory/uncertainty
and refractory/Mesh event timing separately. Do not select margin
threshold after seeing held results and claim independent success.

### Evidence integrity and hardening

Strict original CI verifier reconstructed exact model/calibration
and all 808 native physical frames. Separate local downloaded-artifact
verification with NumPy 2.3.5: same exact raw frame, source/witness,
model/calibration and stored ticket/evidence digests; 49/49 sources,
808/808 frames, 10/10 held, 4/4 signed. Derived ticket SHA byte-exact
3/10; derived physical evaluation SHA 0/4 due last-bit float differences.
Portable mode only relaxes comparisons of **derived FP64 scalars**:
relative 1e-12/absolute 1e-14; cancellation-sensitive factor
relative_residual/directional_share alone absolute 2e-12 (observed
6.00e-13 and 1.29e-12); topology, categorical decisions, stored hashes,
raw dose, arrays, source plan, model/calibration remain exact.
Strict mode remains default. Recompute prior/oracle/fixed comparison
and Brier as well. Future receipts include exact fit prior/scale.
Additional local contracts: duplicate owner-form/clock, forged fit
parameters, frozen physical calendar tamper, portable metric/hash
tamper. Local 7/7 PASS. The hardening commit does not change model
algorithm, registered calibration, data, or default production runtime;
repeat CI will qualify it separately.

## Proposed HMT15 — Factorized Refractory-Metabolic Event Geometry & Locality-Selective Credit

Prioritize two explicit, independent gates rather than amplify router:
1. Forecast ATP/ADO headroom over the future event window (a bounded
   trajectory + uncertainty); then a separate membrane/refractory
   harmonic clock for local delivery. Current headroom is a survival
   constraint, not hardcoded clinical constant.
2. Select candidate local harmonic planes using genuine source-resolved
   history of Mesh event energy, recurrent leakage and held readout safety.
   Require new owner seeds, form-disjoint panels, matched-pulse fixed
   comparator and strict native protected readout/EOS before writes.
3. No new native source qualification or G3 launch until independent
   behavior and exact runtime review. HMT14 is experimental; it is not
   an autonomously learned skill or a measured whole-organism acceleration.
