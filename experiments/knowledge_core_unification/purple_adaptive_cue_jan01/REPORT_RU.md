# PURPLE Wave18 — adaptive nuisance cue experts, adversarial aliases and width

**NO-GO как default.** Адаптивный относительный контраст может сохранить выигрыш Wave17 и уменьшить ошибки на идентифицируемых negatives, но нельзя различить отсутствующую запись и известную запись с в точности одинаковыми наблюдаемыми входом/контекстом. Независимое измерение сенсорного сдвига частично разрешает известные relative aliases, одновременно пропуская ложные absent aliases. Более высокая размерность улучшает обусловленность, а не идентифицируемость при одинаковом точном содержании.

## Механизм

Typed candidate-only Cue + необязательные **экспериментально наблюдённые reference pairs** (baseline/current), сформированные независимо от цели. Метаданные не witness, не факт, не разрешение на действие. Никаких истинных идентификаторов, labels или скрытых признаков класса шума на входе selector. Actual KnowledgeBody/Atlas receipts, source-complete sole CompactGate. Все конкуренты определяются authoritative directory, каждое поле независимо декодируется из M и проверяется source pin. Flat эксперт получает те же cue/metadata/факты и те же вычисления. Никакого дополнительного семантического индекса или второй копии fields.

- Expert absolute Huber, relative median-center, blend, crossfit. Crossfit оценивает общий сдвиг на чётных facets и проверяет на нечётных, затем наоборот; residual coherence и effect оцениваются без labels.
- Corrected expert использует медиану независимых reference differences, reject malformed/missing/unstable metadata. Reference-adaptive может выбрать corrected при corroboration raw/relative или согласованных split residual/reference, иначе безопасная absolute/relative ветвь. Adaptive без references использует абсолютное/относительное согласие, min support, crossfit coherence/effect, alias margin. Все output candidate-only, no execution.
- Reference сдвиг симулирован физически правдоподобным nuisance: независимые шумные measurements, occasional missing, weak, coherently corrupted metadata. Это исследовательская модель, не нативный sensor Ziwago. Не подавать ground-truth nuisance напрямую.
- Numeric tolerance guards, margin/threshold conservative buffer2e−8; final boundary hardening replayed every frozen held result exactly.

## Независимая selective calibration и adversarial test

FIT23301/23303, CAL23311/23313 disjoint, по 72 requests/world. CAL grid fixed before held. Рассмотрены 3 разных policy **для всех восьми экспертов**: strict_all (zero conflicting/false across every negative, including exact clone), identifiable (zero observed wrong/false except deliberately observationally indistinguishable clone), identifiable_risk5 (diagnostic ≤5% selected-risk on identifiable-only CAL). Clone cases never hidden from aggregate false count. CAL strict forces all metrics to abstain. This is a finite-sample observed condition, not a population statistical guarantee.

HELD23321 mixed64,23323 sparse64 shifted,23327 dense64 shifted,23329 mixed96 shifted. Similar relation aliases 35–60% of source ledger; known exact duplicates, near shape preserving global offset, novel unknown random and absent shifted alias, role mismatch, corrupted reference. Each 96 requests+1 identical-wire pair negative. Total 224 targets+164 negatives. Four held known clean cues repeated byte-identical with target label withheld and marked observationally equivalent novel absent; same decision necessarily. 32 further clone_absent plus four exact pairs are fully counted as false if selected. This deliberately demonstrates unobservable absent identity, not a real source deletion.

| Expert | Identifiable calibration policy: correct /224 | wrong known | false /164 (clone subset) | Diagnostic risk5: correct | wrong known | false (clone subset) |
|---|---:|---:|---:|---:|---:|---:|
| absolute |0|0|0|127|1|41 (33)|
| relative |185|0|37 (36)|185|0|37 (36)|
| blend |138|0|36 (36)|174|0|39 (36)|
| crossfit |179|0|36 (36)|179|0|36 (36)|
| corrected |106|0|19 (19)|139|0|29 (25)|
| consensus |110|0|36 (36)|142|0|40 (36)|
| adaptive |182|0|36 (36)|186|0|39 (36)|
| reference adaptive |141|0|33 (33)|193|0|48 (36)|

Strict_all all experts 0/224 (zero selections, zero observed false). No threshold can resolve exact clone identity without further independently observed information. Relative 82.6% target coverage, known/unknown total selected risk37/222=16.7%; adaptive conservative 81.25%,36/218=16.5% (0 identifiable errors); reference adaptive risk5 86.16%,48/241=19.9%. In risk5 diagnostic excluding clone cases, reference adaptive 12/(193+12)=5.85%, exceeding its 5% CAL setting. No claim of calibrated population confidence.

Relative vs adaptive conservative: offset32/32 both, partial31/32 both, offset+outlier26/32 vs24; reference corrupt32/32 vs31. Adaptive removes one identifiable false at cost of three correct. Reference-adaptive risk5 resolves20/32 known relative aliases but admits8/32 absent aliases and4/32 other absent, declines corrupted-reference positive to19/32 vs relative32/32. This is not a robust gain: more prior information can help, but untrusted reference drift/ambiguous observation is a new failure surface. False candidate is never admitted as fact.

Packed flat and actual 256/512 HKB exact identical decisions for all policies/experts. 12,730 candidate feature rows, worst error2.12e−9; eight actual source revision/revoke transactions add 846 matched rows, old sessions stale, source ledgers/root equal, removed candidate never returned. Full 8-query block aggregate flat/geo read times circularly interleaved shared CPU: mixed64 1098/1248ms, sparse64 1409/1568, dense64 1183/1810, mixed96 2041/2657. Geo build ~2.5–5.4s vs flat171–547ms; 256/512 state, cache and exact wire bytes inspectable in raw. Hard source+M cap common, geometry cache+planner≤2 MiB, flat has no need to use full budget. No unique carrier advantage.

## 256/512 dimension choice under reference repeatability uncertainty

Independent reference-only seed23519, 64 measurements ordinary and 64 shifted; no source IDs, query labels, held outcomes. 90th percentile median reference residual ×2 yields conservative declared noise proxy .0337534/.0698120. This estimates measurement repeatability, not probability of geometric corruption or correctness. Width objective per source mask/domain: raw cost + 120·proxy·facet_count·condition², exact rank/condition check, max75% fill. Compare fixed256, fixed512, adaptive lower/higher estimated uncertainty, stock planner, packed flat. Selected only from source mask/address geometry and declared estimate, not candidate answers. Optional explicit recoding via actual source acquisition, source root/epoch identical, exact source-complete M verification, old issuance object stale, fixed raw and combined cap, cap failure leaves it untouched. This is source recoding, not silent read-side M repair or reconstructed evidence. If recoding emits byte-identical M generation, source epoch and M digest remain legitimately identical even though old issuance object retires.

Fresh independent 3 ×48 cues, seed23421 mixed48,23423 sparse48 shifted,23427 dense48 shifted. All 5 geometry arms per world identical exact candidate features and frozen decisions as flat, per-query and per-expert. Increasing uncertainty proxy chooses lower condition but greater bytes in mixed/sparse; dense chooses singleton256 cond1 and greater directory bytes. For illustration (measured width pass before final explicit per-query assertion; final timings raw):
| World | Stock wire B | Fixed256 wire/cond | Fixed512 wire/cond | Adaptive low wire/cond | Adaptive high wire/cond |
|---|---:|---:|---:|---:|---:|
| mixed48 |203066|215246/4.45|215824/3.90|214981/4.10|227436/2.81|
| sparse48 |149479|158799/4.26|158047/3.44|158611/3.35|161973/3.02|
| dense48 |258181|293309/1|277400/4.05|293309/1|293309/1|

Adaptive cold recoding ~2.3–3.4s, fixed256 ~0.5–0.8s, fixed512 ~2.6–3.1s, shared CPU and standalone exact geometry checks. No robust latency/wire benefit vs current stock; stronger conditioning carries cost. Crucially, a width selector operating on exact same source facts cannot resolve observational aliases by changing dimension. Uncertainty score numerical, not semantic admission.

## Fresh-process memory

Independent seed23513 mixed48, hard1 MiB source+M cap and 2 MiB planner/cache max, 48 shifted cues, same frozen conservative adaptive expert. Both carriers 854 eligible features and exactly same 28 selected address candidates/refusals. Flat warm heap1,301,414B, RSS44,972KiB, traced warm peak3,899,256B; geo heap2,652,650B, RSS60,740KiB, traced warm peak7,352,284B. Equal maximum allowed resources, not equal realized use. No retained field cache. Exact read throughput and source qualification are not native organism response or EOS.

## Дальнейшее направление

Information/identifiability limit exposed by exact observational twin is stronger than adding more dimensions or tuning rejection: unknown identity/role/context requires independently observed evidence and uncertainty-preserving proposals, not a forced guessed fact. Promise of relative shapes remains within identifiable nuisance settings. Investigate actual independently sourced context evidence or multi-time trajectory before promoting an adaptive expert. No runtime, default, main/multidimensional writes, GPU or native Ziwago claims.

Final focused/regression: **146/146 passed** in 47.450s, including8 new checks. Final width replay all three worlds passed explicit per-query exact decision parity under conservative boundary guard. Final adaptive low/high read ms mixed460/579, sparse509/519, dense689/624; no source-content change. Repro: `python -m experiments.knowledge_core_unification.purple_adaptive_cue_jan01.benchmark fit`, benchmark0–3; uncertainty; width_panel0–2; heap_panel flat/geo. CPU OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1. Raw JSON includes complete experiment feature rows/proof IDs for independent falsification.
