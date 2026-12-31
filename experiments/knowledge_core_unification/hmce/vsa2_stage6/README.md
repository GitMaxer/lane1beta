# HMCE2 VSA 2.0 Stage 6 — Context-Conditioned Polysemy & Adaptive Semantic Microzones

Detached research donor for common Wave16 at `635879821aae99caf09a74582ff2cbde66fcccaf`. No changes to the common runtime, production HKB owner, decoder, MESH or native learning rules. Source-qualified semantic candidates are **not** authorized facts or executable instructions.

- `polysemy.py`: identical predicate BPE keys, independently observed context views, external source witnesses, immutable predicate-local candidate charts, independent fit/calibration, single or multiple regions, contrastive region-local rejection, frozen policy Θ, changes to memory M, localized acquisition/conflict/revocation, cold reopen and alternative branches without mass renormalization.
- `geometry.py`: **separate synthetic 64-axis experiment** with three vertices per microzone, ordinal level, independently calibrated anisotropic tangent metric; equal-information flat comparison and explicit unknown axis mask. The 64 semantic categories remain 64; vertices and feature widths are not additional semantic dimensions.
- `hkb_bridge.py`: actual shared ExperienceCore acquisition; observed-only public gate and separate diagnostic HKB retrieval at both 256D/512D, same-information flat compare, exact correction/revocation controls. Inferred candidates never pass as observed cue.
- `scoped_hkb.py`: separate charge-only public chart attempt with independent external source annotations and the unchanged common sample requirements, comparing stock64 with observed predicate-excluded context64.
- `native_input.py`: actual Flat BPE/64D token input; fresh holdout, native-only / lexical-only / hybrid, single/adaptive and local/global contrast controls. The 128 native summary and 768 hashed lexical features are diagnostic representations, not an increase in the number of semantic categories.
- `physical.py`: actual cortical ticks in disposable Wave16 runtime. Independently sourced reference HKB semantics at a fixed observed address, identical ambiguous cue per state, stock/bound/Gram-matched sham and flat controls, all seven physical dendritic channels, learned diagnostic alpha gains and permutation, individual alpha-channel ablations and exact rollback. No automatic native write or generation.
- `test_stage6.py`: invariants and fail-closed tests.

## Reproduction

Use the full common code from the specified commit rather than older research runtime files. Copy only donor packages. Original GPT2 vocab and merges are required; asset hashes are asserted.

```sh
git worktree add --detach /tmp/hmce2-wave16 635879821aae99caf09a74582ff2cbde66fcccaf
cp -r experiments/knowledge_core_unification/hmce/vsa2_stage{5,6} /tmp/hmce2-wave16/experiments/knowledge_core_unification/hmce/
# Supply original data/gpt2/vocab.json and merges.txt.
cd /tmp/hmce2-wave16
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=tests:experiments/knowledge_core_unification/vendored_frontier:experiments/relational_fiber:experiments/multidimensional_knowledge/fabric:experiments/multidimensional_knowledge/fabric/integrated:experiments/knowledge_core_unification/core:experiments/hmce/typed_atlas:experiments/hmce/ukc_bridge:.
python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_stage6.test_stage6 experiments.knowledge_core_unification.hmce.vsa2_stage5.test_stage5 experiments.knowledge_core_unification.global_merge.test_role_frame_chart experiments.knowledge_core_unification.global_merge.test_role_frame_owner experiments.knowledge_core_unification.global_merge.test_joint_knowledge
python -m experiments.knowledge_core_unification.hmce.vsa2_stage6.native_input --out /tmp/stage6-native.json --raw /tmp/stage6-native.jsonl --seeds 8311 8317
python -m experiments.knowledge_core_unification.hmce.vsa2_stage6.physical --out /tmp/stage6-physical.json --raw /tmp/stage6-physical.jsonl --seeds 8311 8317
```

Run sequentially on CPU. Raw files must not exist before invocation. See REPORT.md, summary JSONs and SHA256SUMS. The exploratory run preceded the local chart changes; it is retained as a historical rather than current-code exact reproduction receipt.
