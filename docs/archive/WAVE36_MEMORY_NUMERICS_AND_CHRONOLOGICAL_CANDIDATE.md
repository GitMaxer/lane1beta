# Wave36: native memory input/receipt integrity and strict chronological-window candidate

Base `f0ff9fe`. CPU PyTorch 2.16, OMP/MKL two threads. No live G3, GPU, checkpoint, role/VSA identity or native scheduler/learning-rule activation. This wave separates corrected invalid native behavior from a strictly offline candidate experiment.

## Reproduced actual baseline defects

- **Waking admission:** both public `Hippocampus.step` and `DualHippocampus.tick` accepted a NaN EC input and advanced/mutated their runtime state. A malformed direct width threw *after* tick advanced. A legitimate direct 1-D single sample and its `[1,N]` representation returned different EC ranks and context EMA (L2 difference 1.267), because `.mean(0)` on the vector broadcasts a scalar. New shape/device/dtype/finite preflight before owner clocks, work-memory and training, and explicit batch-one normalization. Dual input pad/trim remains its existing adapter; normal compatible AMP domains accepted. This guards invalid inputs, not arbitrary pre-existing damaged model state or full callback rollback.
- **EC numerical overflow:** finite `1e20`-scale input overflowed ordinary FP32 square RMS; output instead collapsed toward zero-drive grid phase (L2 difference 5.783 versus unit amplitude). Overflow-only scaled fallback computes `z=x/max|x|`, then normalizes `z` by its RMS; finite ordinary RMS path unchanged. On accelerator the fallback selection is tensor-side, no new scalar branch synchronization. This preserves existing small-amplitude clamp, not a new EC learning policy.
- **CA3 receipt integrity:** NaN retrieval cue previously produced an all-zero apparent recall while persisting all NaN drive metrics. Validate cue shape/dtype/device/finiteness and finite gain before computing; reject nonfinite final drive receipts rather than publishing an apparent valid recall. Direct prediction cue checked likewise. CPU scalar readback kept after benchmarking; accelerator branch packs the same independent four scalar RMS values into one transfer, not GPU tested.
- **DG neurogenesis:** NaN novelty passed through Python clipping and actually replaced two cells. Finite modulator admission before age/RNG/cell mutation. Same scalar median and oldest-first selection values; pack DG usage and median into one host receipt rather than per-cell reads. Device-related GPU row assignment was not tested; no GPU claims.
- **REM bridge callbacks:** actual optional bridge callback evicted a row after the first pair and caused `IndexError` mid-REM after writes. Pin EC/CA3 observations and selection epochs before callbacks, recompute concept projections as before (callback can update concept weights). Remap returned trace-pair indices to surviving unique original row identities and require byte-identical EC/CA3 and cortical trace receipts. Missing/altered source pair omitted from index handoff and counted in `interleaved_pairs_unresolved`; total `interleaved_pairs` still reports actual pair executions. Ordinary no-callback selection and aging semantics unchanged; this does not promise rollback of arbitrary external mutation/failure. Callback-only pinning copies relevant trace tensors, intentionally not native no-callback overhead.

## Validation and measurements

Broad memory suite **293 passed**; final targeted 141 passed (overlap). Old functions loaded from `git show f0ff9fe` in isolated same-process CPU fixtures:

- 20 actual public Dual waking ticks, alternating learning enabled/read-only, complete output and state SHA identical: FP32 **and CPU BF16 autocast**, repeated after final CPU metric-path adjustment.
- REM32 real stored episodes, normal no-callback and non-mutating bridge callback, exact whole state SHA, result and actual callback argument SHA.
- DG neurogenesis at 256 and 2048 cells, 12 alternating full report/state SHA pairs each, median 1.718→1.578 ms (**1.09×**) and 10.168→2.750 ms (**3.70×**), respectively.
- 64 actual CA3 recalls and metric state: 12 exact output/state SHA pairs. Initial packed-CPU experiment had 54.691→96.493 ms (0.57× under concurrent workload); final retains scalar CPU path and checks inputs, 71.075→93.895 ms (0.76×, 12 exact pairs). Correctness guard has measured cost; no claimed CA3 speed-up. Packing arithmetic itself matched in CPU comparisons, accelerator transfer count reduction is theoretical/unmeasured.

These are CPU fixture-level timings under concurrent workload; no whole-organism runtime or GPU extrapolation. Deferred: extremely long-lived FP32 DG usage counters can lose unit-increment resolution near the mantissa limit; changing accumulator dtype would affect checkpoint identity/migration contract and needs a dedicated exact-state plan. Raw CA3 score/cleanup gate semantics remain scientifically undecided.

## Offline candidate: attested predecessor/successor replay window

`audit_chronological_replay_candidate` in `ziwago/memory/address_diagnostics.py` is a read-only analysis entry point, never called by the living scheduler. It preserves the exact native **seed priority mass** from `_prepare_swr_replay`, then compares the existing contiguous-storage window's *strict provenance eligibility* with an alternative constrained to connected, attested chronological chains. It does **not** make a RNG draw, execute selected events, add knowledge, write weights or change the default legacy transition policy.

Algorithm:

1. Count unique `(source_sha256, trajectory_id, step)` claims across all episode rows. Only the existing `_provenance_adjacent` rule (same source/trajectory, consecutive step, exact predecessor physical tick, unique both endpoints) creates a predecessor/successor edge. The graph is a union of acyclic paths. Duplicate/missing/disconnected records form unknown or isolated components, never inferred links.
2. For every native seed index, use its unaltered positive multinomial weight. The candidate clamps its replay window within the seed's own attested ordered component, allowing a shorter window when no further observation exists. A singleton still retains seed mass; it yields zero transition. Fixed forward/reverse stay fixed; candidate `auto` deliberately replaces storage-position eligibility with local chain-position/effective-window length while retaining the original global error threshold. This auto amendment is a new candidate, not an asserted native policy.
3. Enumerate every seed, recording native and alternative windows, ordered attested identities, probability, eligible/proven counts. No causal inference from storage adjacency. For each alternative window every pair is verified by the same strict predicate.
4. Exact conditional expectations `E[events]`, `E[proven]`, `E[blocked]`, `P(any proven)`, proven/event and cost/proven are computed over the sampler distribution. Cost `a E[events] + b E[proven]` uses explicit caller-supplied nonnegative units, not hardware timings. No division by zero disguised as a finite result.

Actual synthetic tests use real `Hippocampus.store_episode`. Four rows A0,B0,A1,B1, two attested chains, k2: native strict expected proven=0; candidate expected events=2/proven=1 for all three directions. Permuting storage order changes native window identities, but candidate observed identity/direction plans match on this fixture; FP32 priority-reduction permutations need not be bit-identical in general. Invalid/duplicate chronology mass stays singleton with no invented edges.

Larger fixture: 8 trajectories × 16 steps, **128 interleaved rows**, all **120** adjacent pairs attested, k=4. Exact conditional expectation for forward/reverse/auto:

| Metric | Native storage windows, strict gate | Offline attested-window candidate |
|---|---:|---:|
| E[events] |4|4|
| E[proven] |0|3|
| E[blocked] |3|0|
| P(any proven) |0|1|
| Proven/event |0|0.75|
| Abstract cost (a=b=1) |4|7|
| Abstract cost/proven |undefined|2.3333|

Computation was 6.2–15.7 ms per direction on this CPU bank, unchanged complete runtime SHA. This removes storage-order confounding in a constructed setting; it does not demonstrate useful language, better retention, reduced measured cost or actual G3 chronology coverage. More accepted transitions may cost more work, as the table explicitly shows. Unknown trajectories will lower yield; duplicate/absent provenance cannot be rescued by weighting. Do not execute this candidate without pinned native-state identity, documented association-vs-transition policy and a fresh matched native experiment.

## Scientific motivation and next gate

Moore & Atkeson, [Memory-Based Reinforcement Learning: Efficient Computation with Prioritized Sweeping](https://papers.neurips.cc/paper_files/paper/1992/hash/55743cc0393b1cb4b8b37d09ae48d097-Abstract.html), used predecessor transitions to prioritize model-based backups; Schaul et al., [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952), explicitly studied sampling bias and prioritization. These motivate separating **which seed** receives credit from **which observed transitions are valid**, not copying an RL backup/importance weight into synaptic physics. Mattar & Daw's [prioritized memory access](https://doi.org/10.1038/s41593-018-0232-z) suggests assessing expected downstream utility, yet a chronology-valid transition is only an admissibility gate, not evidence of utility.

Before any activation: compare exact-source G3 observations on family-disjoint traces under protected rollback, matching seed priorities and total physical replay/event budget. Log actual provenance coverage, native sequence/retention with no generated labels promoted to observation, chemistry corridors and free language. Keep strictly observed SWR credit and constructive REM association distinguishable. Use paired family-level metrics and per-proven-transition wall time only if both arms produce measurable accepted transitions. No claims of capability until actual native results support them.
