# ZANO offline research references (Waves 31–35 and Wave40 controls)

Waves33–35 promoted from `research/zano-neurodynamics` at `09b0400d2e1e2ad9a3d413c41077f050b6c4b945` as explicit research tooling only. The live organism, trainer, runtime/state format, physical clock and source selection do not import or call this package.

- `causal_genome`: immutable contact identities, protected slots, paired intervention and train-only selection with independent validation veto.
- `structural_repair`: bounded simultaneous finite group search, exact nonnegative-loss screening (conditional on deterministic independent evaluator), reserved validation budget, immutable proposal apply/rollback. This is not a live graph mutation or a physical ATP budget.
- `adaptive_horizon`: conditional value-only bounds under a declared held operator and numerical model. Optional advisory only; cannot authorize physical tick suppression, source/eligibility substitution, or training.

From repository root:

```bash
python -m tools.probes.zano_research.audit_causal_genome
python -m tools.probes.zano_research.audit_structural_repair
python -m tools.probes.zano_research.audit_adaptive_horizon
```

All three support `--reference-only` for NumPy-only reference experiments. Full commands construct disposable synthetic native CPU Mesh owners; no checkpoint/learner or live integration. Paired batch benchmark is **forward-response/traffic only**, not batch-averaged eligibility/RNG parity or end-to-end speed. All held horizon physical ticks are executed.

The original research branch and [issue #17](https://github.com/GitMaxer/lane1beta/issues/17) hold remaining native admission and negative results. Wave36 live/trace replay, Wave31–32 active chemistry/topology, Wave37–40c scheduling/metadata are intentionally not promoted.

## Wave31 and Wave32 diagnostics (Wave40-corrected)

Selected explicitly from `0eebb7d5d10e9bfe96dc213f953d10fdb8faa8ff`.
These modules are offline controls and do not alter any native package or
trainer. The Wave40 private-anchor reader, passive-only delay proposal and
phase gain, native replay, and cost scheduling are **not included**.

- `recurrent_transport` compares the native silent FP64 formula to the separate
  capacity-conserving candidate, optionally returning per-contact
  (source, slot, target) offered/delivered/returned flux. It is precompetition
  numerical activity, not ATP, native eligibility or credit. Candidate
  conservation holds by construction; it deliberately retains dead-row
  shares and normalizes admitted near-unit rows. It is not a parity-preserving
  optimization or only a fix for native clipping.
- `resonant_wiring` is a chronological held-out association/phase estimator,
  not a causal-path detector. `interventional_lag` is an independent balanced
  paired/sham/cut-path signed max-stat control. It takes registered bounded
  arrays, and does not authenticate caller provenance or assignment. It
  reports a first detectable arrival distinct from the unique-peak gate.
  Its optional bounded proposal is an offline integer only; it cannot
  retime an emitted event or a live owner. The disposable queue is a
  reference model, not native delay wiring.

From repository root:

```bash
python -m tools.probes.zano_research.audit_recurrent_transport
python -m tools.probes.zano_research.audit_wave40_transport
python -m tools.probes.zano_research.audit_wave40_intervention
python -m pytest -q tests/test_zano_*.py
```

All native calls construct disposable CPU Mesh owners with synthetic inputs;
there is no checkpoint input or trainer. The first audit also supports
`--reference-only`. The current-main witness has 12 native control groups,
36 per-slot synthetic shadow profiles and three independent paired native
source controls. In the forced hub example, native clamp mass 50.484004
vs candidate 58.88 equals the expected post-decay 58.88; the candidate's
returned mass is 8.396. This is not a training incidence estimate.

**Counterexample retained as regression:** For a 3-node directed cycle,
x=(2,1.8,1.9), retention .92, mobility .15, all unit weights, the native
unclipped recurrence is (1.8262,1.6836,1.7342), but the candidate
(1.724,1.6836,1.8364) returns .1022. Both masses 5.244, and native
clamp loss is zero. For a zonal input 1.7751 on node0, native source is
recurrence (-2) and actual zonal eligibility is zero; the hypothetical
candidate selects zone0, whose recalculated zonal drive is 1.0.
No candidate state or learning applied. Thus selection/credit must
be independently evaluated even without native clamp loss.

Delayed transport audit: 32/32 planted trials pass; 0/32 each hidden
common cause, wrong delay, alias and cut leakage pass. Passive estimation
accepts all the hidden-common-cause controls. Actual native Mesh detects
arrival on tick 1 in 3/3 seeds but rejects the unique peak in 3/3, so
first detectable arrival does not establish a safe live delay correction.

## Unpromoted native and scheduling gates (issue #17)

- Native ATP/glia/Genesis opt-in branch at `396888bd` is still not admitted:
  all seven tiny pilot arms failed held-out native role transfer. No
  production chemistry, topology or credit changes are selected here.
- Wave36 frame-safe replay/capture + native SLL settlement in Wave40 was
  exact on isolated held Mesh owners, but whole-organism integrated clock,
  consumer ownership, real rollback and GPU parity are outstanding.
- Latest Wave40c economic consolidation (CI run 52170586444, artifact
  18000563092, ZIP SHA256
  11afe5ef374d17ffb2884bffb52b1264d38bc688564e0ac75b933bd722dcab1a):
  13,824 unique logical capture parity ticks, 18 timed endpoint repeats.
  Aggregate three-session wall time incl persistence at width32:
  consolidated 2.369708 s vs Always 2.285334 s (+3.69%);
  width128 2.562813 vs 2.490302 (+2.91%). Better than cold adaptive at
  both widths, but Always remains best static. No native scheduler
  activation or actual energy claim.
