# HMCE2 VSA 2.0 Stage 7 — Dendritic Semantic Contrast & Somatic Resonance

Detached experimental donor on the exact common Wave16 commit
`635879821aae99caf09a74582ff2cbde66fcccaf`; preserves the shared runtime,
Stage6 and production checkpoints. No default activation, no new fact owner.
The semantic category space remains 64D, and unknown categories are masked.

## Mechanisms

- `soma.py`: a bounded, calibrated, phase-invariant pre-somatic contrast
  transfer over actual seven native DendriticTree branch activations. It calls
  the original step once, leaves branch dynamics/plateau/BAC/chemistry in the
  actual owner, replaces only the returned conductance at the existing
  dendrite→soma boundary, and updates the corresponding somatic prediction.
  Source fit only; no target label or token. Calibration preserves alpha mass,
  bounds branch scaling, fixes a common-mode native output reference and limits
  the signed residual to at most 0.35. Post-gain is a separate fit-displacement
  matched control; existing centered-basal-drive is a distinct native control.
  Inference-only scoped hook, restored on exceptions. For training, the
  native credit law would need new qualification; this module is not a
  production native weight/update implementation.
- `physical.py`: fresh ambiguous cue families, same externally sourced
  HKB reference field at 256D/512D, exactly matched direct flat cue and
  ensemble-Gram orthogonal sham. Actual spiking cortex and MESH ticks, real
  pre-/post-conductance, all seven contrast ablations and full state/RNG rollback.
  Independent ridge readouts are diagnostic, not native decoder training.
- `generation.py`: bounded public native free decoder, full 50,257-entry
  BPE output inventory initialized once, selected actual single CA3 pole
  reference intervention, no teacher/target tokens or output restriction.
  Distinct generated sequences are not proof of meaning. Raw output and
  selection receipts kept privately.
- `chart_transport.py`: learned rank-one affine, invertible sensor-view map
  over the actual 64D predicate-excluded context features. One direction is
  learned from separate informative-versus-underspecified fit observations,
  not predicted identity. Fixed gain, spectrum-matched random-direction
  control and actual common ExperienceCore with unchanged default policy.
  Query uses independently annotated field only; missing stays empty.
- `axis_corpus.py`, `axis_coverage.py`: separate authored primary-annotation
  corpus over all shared categories. Independent native BPE/64D observations,
  64-way readout controls, source-backed HKB acquisition with two independent
  external annotations per category, 256/512D parity, unknown/revocation
  and unaffected-axis tests. Primary annotations are not exhaustive semantic
  labels; HKB reference acquisition is distinct from native classification.
- `audit.py`: independently recomputes the original somatic transfer from actual raw native branch/alpha receipts, checks agreement with the saved stock conductance, and reports phase-conditioned contrast and ablation energy.
- `test_stage7.py`: fail-closed and rollback invariants.

## Reproduction

Use a disposable full checkout of the exact common commit. Do not copy
older research branch runtime files. Supply original GPT2 vocab and merges
(hash verified). Copy only the donor packages Stage5, Stage6 and Stage7.

```sh
git worktree add --detach /tmp/hmce2-wave16 635879821aae99caf09a74582ff2cbde66fcccaf
cp -r experiments/knowledge_core_unification/hmce/vsa2_stage{5,6,7} /tmp/hmce2-wave16/experiments/knowledge_core_unification/hmce/
cd /tmp/hmce2-wave16
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=tests:experiments/knowledge_core_unification/vendored_frontier:experiments/relational_fiber:experiments/multidimensional_knowledge/fabric:experiments/multidimensional_knowledge/fabric/integrated:experiments/knowledge_core_unification/core:experiments/hmce/typed_atlas:experiments/hmce/ukc_bridge:.
python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_stage7.test_stage7 experiments.knowledge_core_unification.hmce.vsa2_stage6.test_stage6 experiments.knowledge_core_unification.hmce.vsa2_stage5.test_stage5 experiments.knowledge_core_unification.global_merge.test_role_frame_chart experiments.knowledge_core_unification.global_merge.test_role_frame_owner experiments.knowledge_core_unification.global_merge.test_joint_knowledge
python -m experiments.knowledge_core_unification.hmce.vsa2_stage7.physical --out /tmp/physical7.json --raw /tmp/physical7.jsonl --seeds 8311 8317
python -m experiments.knowledge_core_unification.hmce.vsa2_stage7.native_input --out /tmp/input7.json --raw /tmp/input7.jsonl --seeds 8311 8317
python -m experiments.knowledge_core_unification.hmce.vsa2_stage7.audit /tmp/physical7.jsonl --out /tmp/audit7.json
```

CPU runs sequentially. Physical raw receipts are large; new paths are required.
No native/master checkpoint is written. See REPORT.md and checksum manifest
for evidence and limitations.
