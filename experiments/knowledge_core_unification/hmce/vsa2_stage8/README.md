# HMCE2 VSA 2.0 Stage 8 — Event-Qualified Somatic Credit & Grounded Semantic Acquisition

Experimental donor on exact common Wave16 `635879821aae99caf09a74582ff2cbde66fcccaf`.
No runtime code, canonical 64-axis schema, checkpoint, main or shared branch changes.

## Mechanisms

- `event_credit.py`: a bounded pre-competition retention intervention based on
  actual projected current zonal spikes and earlier MESH state. The original
  MESH integration, chemical qualification and winner decision run unchanged.
  No spikes/events are manufactured. Same-tick winning sparse-edge transpose
  defines local eligibility; actual soma prediction, branch drive, plateau and
  presynaptic input are captured from native owners. Delayed native
  `DendriticTree.learn` applies local residual credit only to contributing
  spiking cells, modulated by measured local ATP/Ado and actual phasic DA.
  Rotated credit within firing cells is an error-norm-matched control. This is
  explicit experimental native-owner training, not a new default online law.
- `physical.py`: actual native reference interventions, paired Gram sham, stock,
  adaptive and fit-fixed recurrence conditions. Two fit cue families used for
  learning, two fresh held families, exact model/RNG rollback between trials,
  native retained parameter tests after an unrelated input and dynamic reset.
  Diagnostic ridge readouts are not the language decoder.
- `speech.py`: native full 50,257-token SLL projector initialization and three
  source-backed local target-token lessons per seed, using actual BPE tokens
  present in fit sentences. Native prediction and local `learn` own the update;
  events are not forged, native no-event refusal is mandatory. Transplant only
  the learned projector and separately learned native dendritic parameters;
  temporary apical/transient state is discarded. Test public free decoder with
  held ambiguous cue, three externally declared HKB source states, real
  bounded continuation, no target restriction or teacher tokens, and sham.
- `acquisition.py`: source-qualified factorized microzone atlas; independent
  sense and temporal category components preserve canonical 64D masks, ordinal
  levels and original simplex coordinates. Geometry chooses one/two centers
  using fit/cal only; nine sense×time combinations held out from both; joint monolithic diagnostic included. Predicate-qualified address binding distinguishes identical fields in different relations. Actual
  native BPE observations, source-backed HKB writes, 256/512D parity, candidate
  composition without fact writes, exact isolated source revocation and
  separate actual public owner chart comparisons. A first-two-proposals native
  attentional bridge is *candidate-only*, never bypassing public factual gates.
- `phase_probe.py`: 12 native source-switch ticks, longer fit-conditioned
  recurrence scalar comparator, matched orthogonal sham. Native same-tick
  `CorticalSynapticMesh.integrate` on an isolated stock copy provides a
  counterfactual at exact same presynaptic state; only actual branch feeds
  the organism. This is not a second full native temporal trajectory.
- `test_stage8.py`: local causality/immutability/composition guards.

## Reproduction

Use original GPT2 vocab and merges hash-checked by the harness. Run on a
**disposable** checkout of the exact common source, not a modified runtime.
Do not overwrite a checkpoint. Stages 5–8 are detached imports.

```sh
git worktree add --detach /tmp/hmce8-wave16 635879821aae99caf09a74582ff2cbde66fcccaf
cp -r experiments/knowledge_core_unification/hmce/vsa2_stage{5,6,7,8} /tmp/hmce8-wave16/experiments/knowledge_core_unification/hmce/
cd /tmp/hmce8-wave16
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=tests:experiments/knowledge_core_unification/vendored_frontier:experiments/relational_fiber:experiments/multidimensional_knowledge/fabric:experiments/multidimensional_knowledge/fabric/integrated:experiments/knowledge_core_unification/core:experiments/hmce/typed_atlas:experiments/hmce/ukc_bridge:.
python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_stage8.test_stage8 experiments.knowledge_core_unification.hmce.vsa2_stage7.test_stage7 experiments.knowledge_core_unification.hmce.vsa2_stage6.test_stage6 experiments.knowledge_core_unification.hmce.vsa2_stage5.test_stage5 experiments.knowledge_core_unification.global_merge.test_role_frame_chart experiments.knowledge_core_unification.global_merge.test_role_frame_owner experiments.knowledge_core_unification.global_merge.test_joint_knowledge
python -m experiments.knowledge_core_unification.hmce.vsa2_stage8.physical --out /tmp/physical8.json --raw /tmp/physical8.jsonl --seeds 8311 8317
python -m experiments.knowledge_core_unification.hmce.vsa2_stage8.acquisition --out /tmp/acquisition8.json --raw /tmp/acquisition8.jsonl --seeds 8311 8317
python -m experiments.knowledge_core_unification.hmce.vsa2_stage8.phase_probe --out /tmp/phase8.json --raw /tmp/phase8.jsonl --seeds 8311 8317
```

All heavy workloads sequential, CPU one thread, original runtime SHA and
seed controls in receipts. Output raw paths must not exist. See `REPORT.md`
for exact observations and limits. `aggregate_metrics.py` reproduces the public counts from the three completed private summary files and tests.log (use --prefix and --out). Raw physiological/speech evidence is
retained in a private archive; only aggregated results are in this donor.
