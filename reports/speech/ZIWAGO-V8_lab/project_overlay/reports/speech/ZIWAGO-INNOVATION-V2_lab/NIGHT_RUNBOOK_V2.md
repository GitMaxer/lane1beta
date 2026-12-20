# Ночная программа v2 — плотный адаптивный график

Начало фиксируется session.json. Прошлая V1: 50 protected jobs за 130.7
минут, медиана job 32.4s, всего 31 мин защищённого исполнения, остальное
анализ/код. 240 новых научных слотов — приблизительный потолок для 10ч
при сходной скорости, не обещание заполнения. 16 repair отдельно.

| Время от старта | Главная задача | Верхний ориентир scientific slots |
|---|---|---:|
| 0:00–0:25 | Инициализация, manifest, все tests, ресурсы, preflight | 0 |
| 0:25–1:35 | Factor query × memory, 4 seed, 8 capture + 16 generation | 24 |
| 1:35–3:10 | State crossover 0/4/12, fixed W, teacher-matched, RNG | 36 |
| 3:10–4:40 | Multi-state W, pooled control, constructor axes | 36 |
| 4:40–6:10 | Diversity clock vs two/fixed17, structured memory, order & transfer | 40 |
| 6:10–7:25 | Local W / Event Ledger if gate passes; else upstream credit & geometry offline | 36 |
| 7:25–8:15 | Efficiency, robustness and focused fixes | 24 |
| 8:15–9:15 | New-seed replication, locked blind once, final counterexamples | 24 |
| adaptive reserve | New high-value registered science only | 20 |
| 9:15–10:00 | Handoff and evidence; no new model jobs | 0 |

All caps sum to 240. If a wave ends early, immediately start next useful work.
If a candidate fails, spend its slots on a different causal question, not
unnecessary repetitions. Preserve at least ~24 slots until final replication.
Use time and new information, not slot count, as research steering.

## A. Factor wave (mandatory first)
`wave_vi2.py --wave factor` uses new state corpus with subjects You/They,
verbs walk/run, 3 TRAIN families, new dev/blind family. 4 fresh base seeds
20264000–03. Four combinations ordered_only/ordered_residual × raster/memory_only.
One physical TRAIN capture per query/seed, two single-projector heads on same
frames, λ=.001 locked before dev. No picking a best seed. 8+16 slots maximum.
Save paired gain/loss, query × view interaction, all first/verb/exact, margin/rank.
A missing TRAIN support stays visible. Don't silently change after dev plan lock.
Use `output/factor_dev_plan.json`. Repair only actual technical fail.

## B. State and random streams (mandatory)
`wave_vi2.py --wave state` uses same ordered_residual/memory_only W from state0,
generation 4/12 ticks, matching TRAIN captures 4/12 and DEV teacher captures
0/4/12: up to 28 slots. The state0 free baseline is already in factor wave.
Compare each pair via `compare_state_vi2.py BASE_JOB OTHER_JOB OUT_JSON`.
Check exact native prep parity, cortical weights, graph, E/T/Z/R, W,
token IDs, state tick chronology, pre-token voltage/threshold/refractory,
ATP/Ca, spiking diversity, sources, first margin, rank, correct, exact.
Do NOT attribute state effects to a single neuromodulator: zero sensory
ticks also change short-term synaptic resources, routing, chemistry,
episodic and homeostatic dynamics. If prep parity fails, no causal conclusion.

`wave_vi2.py --wave rng` up to 8 generation jobs, same constructed organism,
same W, no added state ticks, change RNG after prep to two fixed seeds.
OU noise remains OFF. If both streams are identical in outputs/physical
states, report no effect in this reduced deterministic route, not in general.

## C. State robust W and seed axes
`wave_vi2.py --wave robust` builds multi-state heads from three TRAIN
captures; compare same state0 W vs pooled gamma=0 vs consistency gamma
selected on grouped TRAIN CV. Up to 24 jobs (four seed × two heads ×
three states), skip equivalent consistency when gamma=0. Predeclare
all dev specs in robust_dev_plan.json; evaluate state0 and perturbations.
Report conditional/common-support and unconditional. Do not select by dev
again for these locked comparisons. gamma penalty can suppress useful signal
if state/nuisance and content are not separable. No production.

`wave_vi2.py --wave axes` up to 12 jobs: reciprocal component seed swaps on
two seeds, one axis at a time (MoE, VSA, SLL), new TRAIN capture/head each.
Use only when B confirms useful signal or architecture variance remains.
Compare actual topology/weight/VSA hashes, physical richness and accuracy.
These are constructor-group interventions, not transplant of hidden state.
If swapping SLL E/T does not change `memory_only` features, record expected
insensitivity and don't waste repetitions.

## D. Additional causal waves
Use `session_vi.py --submit SPEC.json` (register before launch, identical
spec returns old status, not new model). Example capture JSON:
```json
{"kind":"capture","seed":20264004,"profile":"native_tree_center","corpus":"state_order","query":"ordered_residual","clock":"diverse","split":"train","modes":["span","raster","count","memory_only","zone_trace","zone_sum_matched","clock_only"],"state_ticks":0,"reason":"test distinct-event acquisition with matched clock control"}
```
Compare two vs diverse vs fixed17 at same seed/query/corpus. Use TRAIN
captures once; fit all needed views with `fit_vi.py JOB OUTPUT_HEAD
--mode memory_only --lam 0.001` (or TRAIN-only auto), then frozen gen:
```json
{"kind":"generate","seed":20264004,"profile":"native_tree_center","corpus":"state_order","query":"ordered_residual","clock":"diverse","split":"dev","head":"fits/NAME.json","head_sha":"ACTUAL_SHA256","reason":"locked same single readout on own prefix"}
```
Only use matching head. Compare state_order (bag matched), transfer (I/We
sing/hear), width 2×32 vs 2×64, memory_reset/continuous/only and zone_trace
vs matched zone_sum. New seed 20264004–31 reserved; no cherry picking.
Use state/axis effects to choose *which* causal question, not simply seed
that works. Baseline `native` and lexical controls retained as needed.
A useful information boundary should trigger offline design using
causal_credit.py, causal_edges.py, local_plasticity.py, margin_guard.py;
test derivative, same-budget projected changes, structural masks, row
normalization, geometry and fixed-branch revalidation. Do not invoke live
upstream learner or invent gates missing from raw frame. Save new implementation
under output/IMPLEMENTATION with tests and next actual-runtime protocol.

## E. W Ledger and efficiency
Only after reproducible frozen dev signal (at least two new seed with real
exact gain and no first-event deterioration, not one lucky seed), optionally
train family0 baseline W, capture other TRAIN observations, transactional
ledger `kind=ledger`, `metric` native/contrast/diag/lowrank/within, `guard`
true/false, `budget` .005/.02, `split=train`; state0 and ordinary head only.
Fit via `fit_vi.py JOB HEAD --mode MODE --lam LAM --scope family0`.
Compare frozen/learned using `fit_vi.py LEDGER_JOB HEAD --promote`,
check versioned DB rescore, old anchor margins, held-out free-run. No self-labels.
If no frozen signal, do not claim readiness and do not spend a full wave on W.
Profile/credit kind still protected, but V1 already confirmed kernel parity
and synthetic VJP. Repeat only with a new meaningful question (e.g. actual
end-to-end timing through full reduced route, large output readout kernel).
Avoid another synthetic VJP solely to fill time.

## F. Handoff and blind
Lock candidate specs before blind:
`session_vi.py --root ROOT --lock-blind JOBS.json` where array lists valid
blind specs (without slot). Then --submit each, no selecting after blind.
Reserve independent seeds and new families. Every row full token vocabulary.
Report failure/abstention, first wrong rank, actual text, gains/losses,
resource/cost. Make no claims of full language or of energy without measurement.
Finalize at 9:15 working deadline; use last 45min for hashes/evidence and
implementation handoff. `build_morning_vi.py --root ROOT --session
output/session.json --out ABSOLUTE_NEW_EVIDENCE.zip`. If estimated evidence
too large, do not delete traces; use new external path with capacity and
document blocker. At V1 scale 240 jobs could require ~10GB raw plus zip;
prefer >=18GB free disk before starting. Actual resource() reserves disk
for existing evidence. Return specified archive and docs.

## G. Adaptive budget and additional implementation
Run `lab/budget_vi2.py --root ROOT` at 30–45 minute checkpoints to estimate
remaining safe waves from actual overall elapsed throughput. This tool
never launches jobs. Keep research log, do not treat forecasts as targets.
Use `state_credit_vi2.py` for offline gradient/budget investigations of
matched observed state pairs only, with unchanged W version and actual
fresh features. It is not connected to live ledger; do not claim otherwise.
