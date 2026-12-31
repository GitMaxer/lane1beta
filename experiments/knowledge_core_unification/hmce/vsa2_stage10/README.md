# HMCE2 VSA 2.0 Stage 10 — Path-Specific Cognitive Transport

Experimental donor, not default production activation. Parent Stage9 published
at `2d6873fd6864ec12670f61c0f144ae61b01dca5a`. Native qualification on the actual
common Wave17 `71b25377522fa0ae8b27dd7034582876d52f50f7` with Stage8/9/10 donor
imports. No checkpoint modification and no changes to common production runtime.

## Native paths and learning

- `paths.py`: Actual current zonal final activity, not a supplied label, latches
  a bounded contrast against prior activity. For the next at most two silent
  awake ticks, project that signed contrast down the existing recurrent sparse
  graph. Within each existing source row, center the edge preference and bound
  displacement by 20% of the smallest active weight times source contrast and
  temporal decay. No insertion or deletion of contacts; preserve row sum and
  unchanged original recurrent retention scalar. Rotate the exact adjustment
  among existing slots for a same-state dose-matched control. Closed-loop doses
  can differ because prior trajectories differ. A copied stock MESH receives
  identical *same-tick* input for counterfactual measurement; only actual branch
  drives the organism.
- Recurrent learning consumes exact current pre-post recurrent-winning edge
  eligibility, actual earlier qualified activity, later normalized recurrent
  residual, and actual `MeshChemicalSnapshot.plasticity_at` samples via the
  native time-resolved `CorticalSynapticMesh.learn`. Zonal trace is zero. Native
  owner handles structural support and normalization. Rotated credit control
  preserves the destination credit norm, not necessarily native update norm.
  Transfer only trained recurrent tensors into exact restored state; native
  held recurrent-only readout separates them from separately learned dendrites.
- `physical.py`: fit reference cues, two fresh held cue families, nine ticks
  per exposure, frozen runtime/RNG apart from explicit learned weights,
  unrelated input retention check. Stock, path, slot rotation, Gram-rotated
  content, learned-only, rotated-credit learned-only.
- `speech.py`: actual three observed BPE token lessons, projector learning
  occurs with baseline dendrites, then original full 50,257-token free decoder
  on a fresh prompt, stock / dendrite-only / projector-only / combined /
  combined Gram-sham. All actual events gate the native update; no externally
  generated output, teacher, ngram, whitelist, or token during inference.
  The input HKB content of this ablation is an independently declared reference,
  not a self-acquired fact; two-token literal hits are not comprehension.

## 64D source geometry and complex qualification

- `axis_geometry.py` / `axis_fresh.py`: all 64 canonical dimensions have a
  separately trained category region; choose full/left/right/middle BPE
  windows and single-centroid/two-lobe geometry only on calibration. Radius,
  score and margin validate admissions. Region geometry may remain inactive
  if no calibration evidence qualifies. External source field uses original
  level and simplex; learned region support is a candidate diagnostic, not
  fabricated quantitative world truth. Other primary labels are competing
  fixture annotations, never proof that every unannotated axis is absent.
  Old and entirely new primary-label test cohorts reported separately.
- `factors.py`: four independent semantic factors (time, role, cause/goal,
  epistemic provenance) with disjoint masks. 54 distinct combinations,
  partitioned by a predefined parity relation into 18 fit / 18 calibration /
  18 held novel. A second 18-clause synonym challenge uses no training or
  calibration examples, plus 18 vague sources across splits. Actual byte-
  aligned native BPE/token64 sensor and lexical/hybrid controls; calibrate
  observed positional windows, not hidden label-dependent windows. Separate
  actual HKB addresses bind predicate and field. Both widths agree before
  composition. Explicit cloned-owner contradictory source addition; measure
  factual conflict, missing paired field, protected other fields. No inference
  writes facts. Synonym forms still share the observed predicate and some
  grammatical structure, not an unrestricted language benchmark.
- `public_chart.py`: separate real common ExperienceCore chart discovery
  cohort; unchanged default policy, source fields supplied explicitly by
  external observation fixtures. Stock64 vs learned factor sensor. Held
  queries use observed reference field for public authority, not inferred
  field. No qualification bypass.
- `bidirectional.py`: candidate-only forward retrieval followed by actual
  HKB field interaction with original 64D, native dendritic branch / spike /
  MESH measurements and fit-only reverse diagnostic candidate to the real
  HKB. Separate external-reference lane even if no autonomous candidate
  admitted; never count a reference as acquisition. Fit-only diagnostic
  map, D1–D7 individually, raw numeric tie rejection and separate strict
  physical calibration (four known plus two vague sources). No public
  execution permit; calibrating a tiny cohort does not establish accuracy. Gram content control and stock.
  No canonical dimensions added from features, windows, lobes or HKB width.

## Reproduction

Use an isolated checkout of Wave17, original GPT2 vocab and merges hash-checked
by harness. Copy Stage8–10 donors; leave earlier integrated modules alone.
One CPU thread and heavy tasks sequentially (Stage8 README environment):

```sh
python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_stage10.test_paths experiments.knowledge_core_unification.hmce.vsa2_stage10.test_semantic experiments.knowledge_core_unification.hmce.vsa2_stage9.test_trace experiments.knowledge_core_unification.hmce.vsa2_stage9.test_local experiments.knowledge_core_unification.hmce.vsa2_stage8.test_stage8 experiments.knowledge_core_unification.global_merge.test_wave17_authority experiments.knowledge_core_unification.global_merge.test_wave17_concordance
python -m experiments.knowledge_core_unification.hmce.vsa2_stage10.physical --out /tmp/physical10.json --raw /tmp/physical10.jsonl --seeds 8311 8317
python -m experiments.knowledge_core_unification.hmce.vsa2_stage10.semantic --out /tmp/semantic10.json --raw /tmp/semantic10.jsonl --seeds 8311 8317
```

All negative or refused results are retained. The complete raw physical,
chemical, source and free-generation receipts stay private. Public donor
contains aggregate-only results and reproducible code.

## Integrated Wave20 boundary

The donor instructions above describe the historical Wave17 replay, not an
instruction to overwrite the integrated Stage8/9 packages or native runtime.
The current Wave20 target retains Wave19's sealed Stage8 and all HMT7 native
code. Stage10's experimental writer now requires explicit owner-local capture
leases and consumes the matching Stage8 capture *before* mutating recurrent
weights, inside one reversible compound transaction. No arbitrary event lists,
copied captures, stale owner states or rewritten event tensors can update the
owner. See [Wave20 audit](WAVE20_HMCE_AUDIT_RU.md) and the bounded current-runtime
`capture_guard.py` fixture. The original `SHA256SUMS` pins the donor contents;
`WAVE20_HARDENED_SHA256SUMS` lists only locally changed/new executable files.

Neither this integration nor an experiment's successful execution qualifies
the mechanisms for native default use or establishes semantic speech.
