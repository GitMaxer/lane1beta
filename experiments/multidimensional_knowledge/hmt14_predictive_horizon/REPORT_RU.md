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
