# Y106: earlier source-only temporal drift subspace has limited transfer

Research inspiration (primary, not claims about Ziwago):
- *Manifold-constrained plasticity enables stable learning in
  recurrent neural circuits*, PLOS Computational Biology 2026,
  https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014719
  models online subspace tracking with supervised adaptive
  readout rather than freezing all neural coordinates.
- *Statistics of cortical representational drift can enable robust
  readout*, PLOS Computational Biology 2026,
  https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014297
  studies how statistical structure and redundancy distinguish
  representation changes from genuine external input variation.
- *Stability through plasticity: Finding robust memories through
  representational drift*, PNAS 2025,
  https://doi.org/10.1073/pnas.2500077122
  links memory robustness and reduced learnability within a
  nonlinear solution manifold, with selective allocation.
  These are conceptual hypotheses, not direct SNN validation.

Using only actual original training-source reads from Y72/Y78
known3847, fit SVD to 18 paired phase2→3 source read changes.
Test energy captured of later phase3→4 changes on same18 old
sources and 18 different source/context pairs. Source/row/target
identity and actual fresh feature SHA, current source authority,
common W at each phase checked. Three actual owners stock/slab/
trust. No held wrapper, no target-based fit, no future test drift
used to fit earlier subspace. Random orthonormal rank-matched
control 32 fixed seeds/directions per rank and mean direction.

| Owner | Rank | Earlier fit energy | Later same-source energy | Later new-context energy | Random new-context energy |
|---|---:|---:|---:|---:|---:|
| Stock |4|71.29%|11.65%|4.84%|.81%|
| Stock |16|98.32%|31.33%|19.11%|3.07%|
| Slab |4|69.88%|20.99%|10.86%|.80%|
| Slab |16|98.46%|44.59%|23.48%|3.15%|
| Trust |4|70.92%|15.48%|9.60%|.82%|
| Trust |16|98.36%|35.80%|23.34%|3.17%|

A nonrandom shared drift subspace exists, but even rank16 trained
on nearly all earlier energy explains only19–23% next new-context
drift. Single mean direction explains2.5–3.0% new-context.
Not enough for fixed drift correction, robust certificate, or
skipping fresh source reads. Supports adaptive online tracking
with explicit current source provenance and independent drift
checks rather than permanent subspace freezing. This is purely
detached geometric evidence, no predictor or live learning claim.
