# P0.4 — native within-neuron dendritic branch-credit bandwidth

**Measured local constraint; abstain from a new branch-specific teaching rule.**
Detached CPU research under the common roadmap branch; no production code/default,
checkpoint, hardware, language architecture, or live update policy changed.

## Source and mathematical question

Runtime pin [4aa4290](https://github.com/GitMaxer/lane1beta/tree/4aa429014f4a06ddc96b5140081389e98d477b6b).
The native [SLL writer](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cortex/spiking_language.py#L927-L980)
projects each actual physical frame's population credit through its zone,
uses `inject_apical_error`, then calls the distinct
`learn_apical_gate_for_tick` receiver. [Column historical admission](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cortex/column.py#L1500-L1590)
binds the exact tick's cloned branch-credit receipt (v1 or v2 bool; fail
closed on missing/invalid old receipt). It does not substitute current
plateaus for historic exposures. [DendriticTree writer](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/core/dendrite.py#L620-L657) computes

```
lr = eta * max(.1, min(2.5, f_mod))    # f_mod = 0 early returns
delta_w = lr * .5 * mean_batch(error[..., None] * branch_on)
next_w = clip(w + delta_w, -1.5, 1.5)
```

With a positive modulation and **one observed B=1 frame**, per neuron the
requested vector lies in the span of its actual nonnegative binary plateau
mask a: delta = gamma e a. For nonzero a, rank one before rounding/clipping;
zero a means rank zero. Coactive branches cannot simultaneously receive
opposite-signed changes from that scalar on that tick when the prior gate is
in its admitted clip interval. Rounding/clipping can zero some coordinates
and alter applied direction, not reverse the requested sign. This is not a
Jacobian through the entire native nonlinear circuit; multiple distinct
masks, temporally varying signs or batch>1 may increase reachability.

A normalized opposite two-coordinate contrast d on two coactive branches
has a·d=0 and residual fraction 1 against their single-mask span. For
multiple observed masks we compute exact rational row rank, and rank after
adding d; we **separately** count all observed masks and masks with nonzero
actual teacher scalar. A span is a linear upper bound, not an assurance of
controllability under the native fixed sign sequence/step budget/clipping.
See [initial research proposal](https://github.com/GitMaxer/lane1beta/blob/96ea46350af03c21fe1544a76a5e9bbe133f243f/reports/research/web_research_20261228_1h/NOTES.md).

## Actual bounded native fixture

One CPU thread/Torch 2.16.0+cpu, seed123, fresh native
`SparselyGatedCorticalMoE(2,128,64)` + current `CoincidenceLanguageLoop`
(two arbitrary registered token IDs 101 and 102). Two genuinely observed
physical ticks per lesson, all source frames retained, explicit route lock
[0,1], external tick context with unit ATP, zero ADO, learning enabled and
fixed 0.2 phasic DA; the first-token boundary is explicitly supplied. This is
a real component/seam, **not Flat, full BPE, learned EOS or an A/B retention
experiment**. Actual stimulus is an artificial constant FP32 3-vector of
width64; stochastic mode turned off in all comparisons. No trained data or
model parameters are loaded.

Three independent restored starting owners:
- ordinary: normal initialized compartments/weights, with deterministic
  mode and the above stimulus/route; **no** forced plateau.
- all: controlled starting physiology matching the eventful Wave35 test
  design (small c_m, FF reservoir 2 with active mask, pre-existing 4ms
  plateaus); not a naturally learned state.
- staggered: same controlled spiking preparation, but starting plateau ages
  explicitly 0/2/4ms in a fixed row/branch pattern. Native step itself
  determines the actual subsequent masks; no replacement post-step mask.

Observer wraps actual column and tree calls only, executes original writer,
and checks the exact independent FP32 oracle against each represented
gate and returned requested mean. Raw binary masks per row encoded as
seven-bit integer and full native scalar errors in receipts. Source/time
stamps checked against every actual frame+active-zone pair. Snapshot covers
complete exported MoE/SLL tensors, clocks and CPU RNG. No integrated
physiology owner beyond the passed component context. Source hashes in
receipt. The only active ziwago runtime delta from the available local
30bda21 checkout to 4aa4290 is criticality.py (verified GitHub compare).
The five relevant file blobs matched exact main; current criticality module
was imported as exact connector-provided **byte-hash verified** source in
memory, not an edited checkout or approximate implementation. The published
script verifies the clean current source blobs and runs directly without
overlay on the pinned checkout.

## Physical credit and rank results

All 3 native lessons returned a genuinely scored update (one teacher each);
6 actual physical ticks, 12/12 native historical gate calls matched the
oracle. Each cohort's population is 256 neuron rows (2 ×128) over two ticks.

| Starting state | Actual final source t1 / t2 | All-mask rank histogram | Nonzero teacher-mask rank | Actual mixed-sign gate rows |
|---|---|---|---|---:|
| ordinary | 128 silent / 128 zonal | 256×rank0 | 256×rank0 | 0 |
| all | 128 zonal / 128 recurrent | 256×rank1 | 256×rank1 | 0 |
| staggered | 128 zonal / 128 recurrent | 256×rank2 | 256×rank1 | 0 |

Ordinary actually had signed nonzero teacher errors on all neurons at t2,
but no branch plateaus; requested and applied gate changes exactly zero.
The controlled conditions had 256 coactive, nonzero-error rows at t1; t2
was recurrent-only and actual teacher scalars zero, despite historical
nonzero masks. Staggered old receipt differed from live cache in both t1
zone calls; correct historical mask used. For all, requested abs sums
0.0018758115 and 3.13698e-7 across two t1 zones; applied nonzero coords
896 and 35. For staggered, 0.0012380009 and 2.08044e-7; applied nonzero
coords 597 and 20. No stock clipping or mixed-sign applied row observed.
This demonstrates rounding can erase requested changes (e.g. weak
participation) and different chronological masks do not automatically
give multiple actual credit directions.

The first lexicographic qualified actual neuron/tick (not selected using a
later score) in staggered was zone0 neuron0 tick1. Mask [0,1,1,0,1,1,0],
error -0.0041428753. Its fixed opposite contrast [0,1,-1,0,0,0,0] is not
in the observed historic span (rank2→3 upon adding d), nor the actual
nonzero teacher-mask span (rank1→2). Four separate controlled clipping
checks on actual history (all/staggered, ± scalar .5, pair initialized
+1.5/-1.5, actual writer) requested ±0.00028124999 on both coordinates;
observed signed motion ±0.00028121471 on only the unsaturated coordinate,
zero on clipped one. No opposite-sign motion. Four missing-tick calls
returned zero with no owner digest change; restored snapshots exactly.

## Matched signed causal perturbations — null downstream

On the exact same staggered post-teacher owner, before the next physical
window, perturb only the selected neuron's actual apical gate vector in
(a) historical mask-normalized direction or (b) normalized opposite contrast.
Fixed epsilon 0.001 and 0.01, both signs, order fixed; no fitted target,
no role labels, and no new training. Eight paired intervention trials
(2 directions ×2 magnitudes ×2 signs), with two actual next ticks each;
stock and exact stock-repeat, 20 measured ticks including controls. Every
trial starts by restoring complete exported native owner and RNG exactly,
then records actual branch drive, somatic prediction, mask, physical
frames and native two-ID raw scores. No scoring receipt left outstanding.
The parallel/contrast directions have matched requested L2 norm; represented
norms logged. No perturbation out of native gate bound.

Local branch drives changed in all eight interventions, max absolute
observed difference 5.84126e-5 parallel, 4.48227e-5 opposite; selected
somatic prediction changed at most 4.76837e-7. The actual branch mask did
not flip. **All 8/8 pairs had both exact physical Mesh frame hashes and
unchanged two-ID raw scores**, all eventful, stock margin 102−101
0.4038273096. The two stock executions agreed in complete exported
post-owner SHA, frames and scores. Complete initial/teacher rollbacks all
exact. These local drive differences do **not** justify a new teaching
channel; no observed downstream usefulness on this fixture. Do not retry
arbitrary larger perturbations to obtain a positive result.

**Gate decision:** source-level rank deficiency and event availability are
verified in the limited tested native seam; a branch-specific teacher
is not qualified for integration. Seek a naturally acquired eventful
A owner, independent B cue families and repeatable signed finite effects
on real raw full-vocabulary content+EOS margin before designing a new
branch-local feedback. Blank masks and event-unavailable cases are
abstentions, not successful learning. No external fitted decoder, default
correction, or inference rule.

## Reproduce / tests

From exact pinned runtime checkout or this research branch, with existing
CPU dependencies, one thread and a new output file:
```bash
P=reports/research/native_validation_roadmap/branch_credit
PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python "$P/branch_credit_probe.py" > new-receipts.jsonl
PYTHONPATH=$PWD OMP_NUM_THREADS=1 python -m unittest discover -s "$P" -p 'test_*.py' -v
PYTHONPATH=$PWD OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider tests/test_wave35_historical_dendritic_credit.py
```
7/7 new tests, 11/11 existing Wave35 native receipt tests passed. Initial
pytest import lacked the already available test dependencies; after
including them, stdout capture needed "-s" in the read-only cloud
sandbox (no temp dir), then existing suite passed. No source test failure
or runtime changes. A probe guard edit initially had a malformed generated
newline; corrected script re-executed and reproduced exact raw JSONL
byte-for-byte. The archived final receipt is from the corrected version.
No wall-time benchmark, GPU, full CI, Flat/chat generation, holdout
retention or production activation qualification. Report-only commit
[skip ci].

Exact SHA256: branch_credit_probe.py
`4a9bff71caa9691665268f2da7fdc587ad963de280041f0edb10c448e71c98e3`;
test_branch_credit_probe.py
`0e986ab8dd27697bf730b8a9ffbd7a650822b4d22c45b8ce7e1aa187f9913a7d`;
receipts.jsonl `7f82792c708704c8ab228484b21b455a451fd7a25f6eb014bdbb0a8c881f7c53`.
