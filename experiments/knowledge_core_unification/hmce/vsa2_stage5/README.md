# HMCE2 VSA 2.0 Stage 5 — Source-qualified semantic frame acquisition

A detached extension, tested against the actual common Wave16 tree
`635879821aae99caf09a74582ff2cbde66fcccaf`. No second HKB owner is
introduced; use the existing shared `ContextReceipt`, `RoleFrameBlock`
and `arrange_slots` code unchanged. No writes to ExperienceCore or native
dendrites, MESH or decoder. The prototype is candidate-only.

- `corpus.py`: authored fit, calibration, held known and held novel
  syntactic families, names and predicates strictly disjoint across lexical
  splits; explicit external mention and predicate spans. Same-syntax hard
  semantic negatives. Swapped mention identities have the same syntactic
  orientation, not the same agent identity.
- `learner.py`: group-balanced regularized role and scope classification;
  six controlled input representations, including exact Flat BPE / 64D
  token geometry. Margins calibrated independently of held metrics.
- `qualification.py`: independent structural frame qualification plus a
  reversible source-qualified predicate type journal. New semantic type
  does not alter Θ; conflict is localized and reversible. Unknown predicate
  or frame refuses. Readout uses the actual common role block only after
  source, scope, input view and expected generation checks.
- `benchmark.py`, `test_stage5.py`: Wave16 native input and unit checks.

Reproduce from a clone of this branch. Use a disposable checkout of
the **exact common baseline**, not the earlier branch's Wave3–6 native
runtime; no merge into common or main. The donor package is standalone
when copied into this tree and does not change original common files.

```sh
git worktree add --detach /tmp/hmce2-wave16 635879821aae99caf09a74582ff2cbde66fcccaf
cp -r experiments/knowledge_core_unification/hmce/vsa2_stage5 /tmp/hmce2-wave16/experiments/knowledge_core_unification/hmce/
# Supply original data/gpt2/vocab.json and merges.txt to the disposable checkout.
cd /tmp/hmce2-wave16
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=tests:experiments/knowledge_core_unification/vendored_frontier:experiments/relational_fiber:experiments/multidimensional_knowledge/fabric:experiments/multidimensional_knowledge/fabric/integrated:experiments/knowledge_core_unification/core:experiments/hmce/typed_atlas:experiments/hmce/ukc_bridge:.
python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_stage5.test_stage5 experiments.knowledge_core_unification.global_merge.test_role_frame_chart experiments.knowledge_core_unification.global_merge.test_role_frame_owner
python -m experiments.knowledge_core_unification.hmce.vsa2_stage5.benchmark --out /tmp/role5.json
```

CPU PyTorch/NumPy, original GPT2 asset hashes asserted. Full per-probe
receipts are stored separately; summary in results.json, uncompressed SHA256
`5fe7abdd2729f0c71da4d8cec0543c1e3a44a801e466d62fd861b5748778dd53`.
See [REPORT.md](REPORT.md) for all limitations. This is not a production
native parser, or evidence of independently learned real-world facts.
