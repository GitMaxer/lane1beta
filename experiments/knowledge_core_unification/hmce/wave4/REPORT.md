# HMCE2 Wave 4 — Causal Spatiotemporal Credit Separation

**Experimental, opt-in. Not approved for integration/release.** Research
branch `multidemensionalHMCE2` only. Base Wave 3
`c02094b3eebf9cb1319b4f59ba46797292d34019`; implementation
`9818b47e78c1bc0576894f85623f3174f45f68f2`. No master, trained checkpoint,
tokenizer, or integration-branch change.

## Scope and reproducibility

See [PROTOCOL.md](PROTOCOL.md) for hypotheses, masks, gains, phase definitions,
data split, teaching versus inference boundary, and admission criterion.
Native package: `01e39c6a32bfd2c6a6854fe90ddd1a1a0a1e670cec609f15be5cf1d346152a8a`
(235 Python source files); exact Wave 4 runner SHA-256
`5eeccc7e7b63d453d7189ed014e333d0d939350d76ccf5b37acd939983ebe471`.
BPE asset pins are in each seed's start record. CPU PyTorch 2.16.0+cpu,
single thread, 2 columns x 128 neurons, all 50,257 output candidates.
Seeds 8311 and 8317, each initialized independently; all four arms restored
from their seed's exact same initialized owner state. Linux executor:
bounded wall time and one thread instead of the repository's Windows-only
Job Object runner; never concurrent heavy training/tests.

The first exploratory run rejected its direct diagnostic because its
evaluation modified the runtime state hash, before an arm was accepted.
See [initial_diagnostic_rollback_failure.log](initial_diagnostic_rollback_failure.log).
The admitted runner explicitly restores a full before-image after each
frozen context and verifies the state hash, while the independent native
free-generation harness retains its original exact physical receipt/rollback
checks. The rejected run is NOT included in measurements.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python experiments/knowledge_core_unification/hmce/wave4/native_credit.py \
  --seeds 8311 8317 --modes causal sham typed stock --out wave4_native.jsonl
python experiments/knowledge_core_unification/hmce/wave4/pack_results.py wave4_native.jsonl
```

The raw JSONL is partitioned losslessly into eight gzip shards, named by seed and
ordered arm index. Each first shard begins with the seed's start record; each
last shard ends with its complete record. Concatenating decompressed shards
in lexicographic order recreates the exact raw run. `native_cpu_summary.json.gz`
is the per-seed per-arm analysis; `native_cpu_aggregate.json` is the directly
readable aggregate from [pack_results.py](pack_results.py). `SHA256SUMS`
binds the source and evidence.

## What changed

- **Native spatial and temporal receivers.** `LocalCredit` exists only in
  an explicit ContextVar, never in the checkpoint or default inference.
  The SLL first verifies the one-use prediction; the intervention takes
  effect at the actual historical Mesh population-credit boundary and local
  basal/apical dendritic contacts. It cannot invent support or add a new
  contact. Its proposed delta norm is capped at native's same-step norm.
- **Phase specialization.** Onset/content/closure use different physical
  latency and seven-channel gains. At the real native projector teaching
  receiver, earlier phase feature vectors remove part of competing phase
  overlap. Native error and scoring remain unchanged. The sham cyclically
  permutes phase assignment while retaining masks and D7 mechanism.
- **D7 occurrence-external trace.** A bounded, exact-source/model/owner
  experimental ledger stores actual query-stage afferent amplitudes after
  successful native onset teaching. No target IDs or answers in retrieval.
  It is discarded per arm, not a native durable hippocampal/checkpoint store.
- **Contextual localization.** After B, independent frozen same-scene
  requested-role contrasts and shared prefix positions measure the actual
  D1–D7 raw input, branch drive/plateaus, formal L5, legacy deep L5+L6, Mesh
  population, readout features and native scores. Candidate arms also remove
  the past-occurrence D7 trace for the exact B+ training source. This direct
  continuous-state diagnostic deliberately DOES NOT release fast ALIF
  adaptation; the separately scored free generation does use the native
  declared release. It is not a matched causal ablation of adaptation.
  Later positions use standardized sequential prefix/history, not answer
  tokens. No exact trained semantic classifier is applied to intermediate
  states.


## Native acquisition results
All figures below are independently recomputed from the raw rows. The primary metric is exact complete three-BPE content **and native learned EOS**, with no reference-conditioned generation. Partial prefixes are secondary diagnostics. Each after-B arm has 8 cases per seed (4 train and 4 held).

| Seed | Arm | First exact /8 | First two exact /8 | Full content+EOS /8 | Immediate EOS /8 | Held first /4 |
|---:|---|---:|---:|---:|---:|---:|
| 8311 | causal | 6 | 5 | 0 | 0 | 2 |
| 8311 | sham | 5 | 2 | 0 | 2 | 1 |
| 8311 | stock | 3 | 1 | 0 | 5 | 0 |
| 8311 | typed | 2 | 1 | 0 | 6 | 0 |
| 8317 | causal | 4 | 4 | 0 | 0 | 0 |
| 8317 | sham | 4 | 4 | 0 | 3 | 0 |
| 8317 | stock | 4 | 3 | 0 | 4 | 0 |
| 8317 | typed | 3 | 3 | 0 | 5 | 0 |

**Aggregate, after A→B:**

| Arm | First /16 | First two /16 | Complete /16 | Immediate EOS /16 | Trained first two /8 | Held first /8 | Old A first /8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | 7 | 4 | 0 | 9 | 4 | 0 | 3 |
| typed | 5 | 4 | 0 | 11 | 4 | 0 | 2 |
| sham | 9 | 6 | 0 | 5 | 6 | 1 | 4 |
| causal | 10 | 9 | 0 | 0 | 8 | 2 | 5 |

**Old A before/after B (two seeds, eight cases each):**

| Arm | First after A | First after B | Two-token after A | Two-token after B | Complete after A / after B |
|---|---:|---:|---:|---:|---:|
| stock | 5/8 | 3/8 | 5/8 | 3/8 | 0/8 / 0/8 |
| typed | 5/8 | 2/8 | 5/8 | 2/8 | 0/8 / 0/8 |
| sham | 5/8 | 4/8 | 3/8 | 3/8 | 0/8 / 0/8 |
| causal | 5/8 | 5/8 | 5/8 | 5/8 | 0/8 / 0/8 |

The causal arm preserved the identical five A case/seed two-token successes from after-A through after-B: seed 8311 A-train ± and A-held −, seed 8317 A-train ±. That is 5/5 conditional prefix retention, not complete content retention.

**Actual examples (causal, after B):**
Seed 8311:
- A-train-1: `caution requires routine routine remains` (token_budget).
- B-train-1: `sender gives gives gives gives` (token_budget).
- B-train--1: `receiver accepts` (learned_eos).
- B-held-1: `sender routine remains sender` (learned_eos).
Seed 8317:
- A-train-1: `caution requires routine routine remains` (token_budget).
- B-train-1: `sender gives sender gives accepts` (token_budget).
- B-train--1: `receiver accepts gives sender gives` (token_budget).
- B-held-1: `remains` (learned_eos).
The target examples are “caution requires attention”, “sender gives letter”, and “receiver accepts parcel”. No arm attained a complete acquisition criterion. The causal rule protects early prefixes, but repeats/mixes content and sometimes fails to terminate or terminates after incomplete content. Reducing early EOS alone could be under-teaching closure; this is not evidence that correct termination has been learned.

## Physical credit and matched budgets

| Arm | Training ticks | SLL updates /48 | Eventless lessons | Sum applied projector delta norm | Sum native Mesh update norm |
|---|---:|---:|---:|---:|---:|
| stock | 224 | 46 | 2 | 16.441535 | 0.001512 |
| typed | 224 | 45 | 3 | 16.073397 | 0.001514 |
| sham | 224 | 47 | 1 | 14.381944 | 0.000882 |
| causal | 224 | 47 | 1 | 14.967702 | 0.000829 |

Each seed-and-arm native teaching advances exactly the same declared tick budget. Norm budgets are per proposed update upper bounds, not asserted equal actual metabolic or synaptic writes. Actual generation may use different numbers of ticks because outputs stop at native EOS or the five-token budget.

| Arm | Receiver | Changed proposal calls / admitted calls | Sum pre/post L2 | Violations |
|---|---|---:|---:|---:|
| causal | mesh | 31/35 | 1.1642 / 0.650074 | 0 |
| causal | basal_contacts | 76/280 | 4.91748e-06 / 4.91748e-06 | 0 |
| causal | apical_contacts | 0/280 | 0 / 0 | 0 |
| causal | readout | 33/35 | 70.0519 / 59.9069 | 0 |
| sham | mesh | 33/35 | 1.21788 / 0.750663 | 0 |
| sham | basal_contacts | 78/280 | 5.57305e-06 / 5.57303e-06 | 0 |
| sham | apical_contacts | 0/280 | 0 / 0 | 0 |
| sham | readout | 33/35 | 70.0519 / 56.5105 | 0 |

Candidate phase-separated proposal norm ratios, not realized weight changes:

| Phase | Mesh retained L2 (sum ratio) | Readout retained L2 (sum ratio) |
|---|---:|---:|
| onset | 0.759 | 0.897 |
| content | 0.482 | 0.853 |
| closure | 0.452 | 0.763 |

Candidate branch-assigned proposed basal L1 mass, D1…D7: 2.5e-06, 4.72e-06, 5.3e-06, 3.03e-06, 3.34e-06, 3.33e-06, 3.02e-06. All seven branches receive nonzero addressed basal proposals, but this is not proof of distinct semantic storage. Actual accumulated basal/apical receiver writes (sum of per-token L2) were 1.1363826099841656e-05 / 0.0. Historical plateau support was zero for the candidate apical receiver; no apical learning success is claimed. Unknown profiles fall through to stock rather than fabricate typed evidence.

## Frozen localization: role contrast under identical shared prefix
Median normalized L2 difference |x−y|/(|x|+|y|), over the two same-scene role swaps (train and held) on both seeds; 4 pairs per mode and position. Zero/zero norms indicate absent signal, not semantic equality. Each layer has a different dimensionality and scale; this is descriptive contrast, not information transfer fidelity.

| Arm | Position | Both eventful /4 | Both silent /4 | D raw | D drive | Formal L5 | Mesh | Features |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 0 | 2 | 2 | 0.2688 | 0.0021 | 0.0000 | 0.0008 | 0.1226 |
| stock | 1 | 4 | 0 | 0.2449 | 0.0023 | 0.0071 | 0.0067 | 0.2910 |
| stock | 2 | 4 | 0 | 0.2574 | 0.0022 | 0.1689 | 0.1142 | 0.2594 |
| typed | 0 | 2 | 2 | 0.2699 | 0.0172 | 0.0014 | 0.0014 | 0.1162 |
| typed | 1 | 3 | 1 | 0.2456 | 0.0171 | 0.0066 | 0.1340 | 0.2939 |
| typed | 2 | 4 | 0 | 0.2523 | 0.0171 | 0.0523 | 0.1151 | 0.2632 |
| sham | 0 | 0 | 4 | 0.2777 | 0.0172 | 0.0000 | 0.0000 | 0.0000 |
| sham | 1 | 4 | 0 | 0.2451 | 0.0171 | 0.1676 | 0.3192 | 0.3192 |
| sham | 2 | 4 | 0 | 0.2643 | 0.0169 | 0.1044 | 0.1127 | 0.2713 |
| causal | 0 | 0 | 4 | 0.2777 | 0.0172 | 0.0000 | 0.0000 | 0.0000 |
| causal | 1 | 4 | 0 | 0.2451 | 0.0171 | 0.1667 | 0.3258 | 0.3222 |
| causal | 2 | 4 | 0 | 0.2643 | 0.0169 | 0.1044 | 0.1055 | 0.2712 |

Observed direct-position-0 zonal ATP across this panel: 0.9496–0.9510. All four causal/sham onset role pairs were both silent (versus two of four in stock/typed), without the native fast-adaptation release and despite non-exhausted ATP. It does not isolate a causal adaptation effect because direct prefix and production rollout have other procedural differences. The role-contrast compression from raw branch projection into branch drive is reproduced across both seeds. The native sigmoid includes a tonic component and the somatic sum is saturating; an existing `center_basal_drive` opt-in is an obvious next causal comparator, not changed in Wave 4.

## D7 retention boundary
- causal: after B restored prior occurrence context for 6/8 trained cases and 0/8 held cases; 6/16 free-generation query sessions had a reinstated first native trace.
- sham: after B restored prior occurrence context for 6/8 trained cases and 0/8 held cases; 6/16 free-generation query sessions had a reinstated first native trace.
- seed 8311 causal, same-owner D7-only removal: actual onset winner counts [0, 0]; readout-feature relative L2 0; branch-drive relative L2 0.
- seed 8317 causal, same-owner D7-only removal: actual onset winner counts [0, 0]; readout-feature relative L2 0; branch-drive relative L2 0.
- seed 8311 sham, same-owner D7-only removal: actual onset winner counts [0, 0]; readout-feature relative L2 0; branch-drive relative L2 1.04528e-09.
- seed 8317 sham, same-owner D7-only removal: actual onset winner counts [0, 0]; readout-feature relative L2 0; branch-drive relative L2 0.
D7 history now crosses previous training occurrences without an answer lookup. It is not generalized relational memory, is not persisted in the native checkpoint and did not demonstrate downstream onset benefit under the matched removal in this panel. No durable attractor claim.

## Rollback, preservation and regression
- Exact same-owner arm rollback: 8/8; same-owner stock versus no-grant independent free rows: 8/8.
- Before training, causal/sham/typed exact matched native free rows: 2/2 seeds.
- Prior Wave 3 balanced-panel stock and typed discrete decoder sequences reproduced: 52/52. This does not claim bitwise equality of every floating receipt across runs.
- Seed 8311: 448 training ticks; 416.2 s wall, peak RSS 840.3 MiB.
- Seed 8317: 448 training ticks; 430.4 s wall, peak RSS 840.3 MiB.

The combined selected regression suite ran 120 tests: **114 passed, six
failed** (one dependency deprecation warning); all 12 new Wave 4 policy
tests passed. The six failures are the existing
`test_scalable_events.py::test_batch_matches_independent_sequential_loops`
parameterizations (batch vs sequential feature values). All six were
reproduced on the unchanged Wave 3 parent in an independent source copy
with verified runtime package SHA
`505a685b5fcaaca8c9c5fd0e28fec3bd0b8103ef02219895612a7bcc187ffe48`
(234 Python files): six failed, three passed. Thus no new regression was
observed in this selected suite; the existing scalable-event equivalence
issue remains open and is not repaired by changing the qualified runtime
after the CPU runs. See [native_regression.log](native_regression.log) and
[parent_scalable_events_regression.log](parent_scalable_events_regression.log).
The first collection failed because sparse checkout omitted the `training`
package; that package was restored from the parent, and the complete suite
then ran. See [regression_initial_collection_failure.log](regression_initial_collection_failure.log).

## Decision and next research
**Mechanism qualified, acquisition and release not qualified.** The causal arm beats the typed baseline on partial prefixes and early-EOS suppression on both seeds; the sham shows part of the improvement is shared by the generic credit restriction. The two-token trained prefix is retained after learning B, but held generalization is weak and complete native acquisition is absent. There is no evidence of improved complete cognitive attractors or of a new persistent native memory module. Keep the candidate opt-in and do not merge to multidimensional/main.
Recommended Wave 5: **Dendritic Contrast Restoration & Phase-Conditioned Sequence Attractors**. (1) Same-owner factorial study of tonic-centered branch drive, plateau thresholds, and fast adaptation release with measured ATP, spike budget and full physical receipts. (2) Disentangle onset/readout projection versus Mesh versus basal contact gating versus D7 with matched budget comparisons; preserve closure on truly correct sequences, not simply attenuate EOS. (3) Learn a native time-local role/context-specific phase representation and event-qualified contacts rather than three global experiment-only prototype vectors. (4) Move D7 into a bounded native episodic eligibility mechanism only after evidence of independent retained content, then test same-scene role swaps, unseen scenes, shared-token interference and A→B retention at wider scales.
