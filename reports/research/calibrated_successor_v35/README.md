# V35 — reserve-calibrated sparse algebraic native successor

Started ~01:41 UTC. V26 strict EXACT monomial fit solves clean pair
XOR but can give confident wrong proposals when the rule shifts.
This phase uses 40 actual native fit lineages and 20 independent
actual native reserve lineages, unique current source/target pair
chronology per V26, heldout 6 per owner. For each of 64 output
coordinates choose best signed unary/pair monomial using **fit**
data only. Predeclared permissive correlation≥.65 & runner-up
gap≥.10; then require reserve accuracy≥.95 for EACH coordinate
(all or abstain). Reserve labels never train monomial selection,
and reserve lineages cannot be queried as heldout. Actual native
source and separately observed target recall required before any
verification; no state writes, no automatic model update or truth.

Ten new actual native owners (2 seeds ×5 regimes), 1320 resident
episodes (400 fit edges +200 reserve edges +60 test trajectories).
Two-bit controlled target noise is inserted in real native observed
CA3 next population at storage, not merely detached training
labels. Regime switch to triple during reserve/heldout, majority
non-affine negative, noisy reserve case. Actual native recalled
source and target already available 60/60.

| Regime (12 test each) | strict proposed/exact/verified | calibrated proposed/exact/verified |
|---|---|---|
| clean XOR |12/12/12|12/12/12|
| noisy fit, clean reserve/test |0/0/0|12/12/12|
| noisy fit+reserve |0/0/0|0/0/0|
| reserve switch pair→triple |12/0/0|0/0/0|
| non-affine majority |0/0/0|0/0/0|

Fit-noise strict valid14/64 and20/64; calibrated64/64 both.
Noisy reserve calibrated54/64 and55/64, explicit whole-vector
abstention. Switch strict all64 but reserve zero valid. Out-of-class
majority ≤1 calibrated valid. **No confirmed wrong native ID.**
This is stronger selective qualification for a specific algebraic
family, not unknown causal change prediction after reserve or a
learned semantic language mechanism. Clean reserve cost 20 native
edges paid; noisy reserve safety sacrifices coverage. No G3 or
production output.

6 focused tests including reserve lineage actual native recall
rejected, disjoint fit/validation inventory, zero verification
budget, V26 exact parity and drift guards. Source motivation:
[IBM VSA algebraic framework](https://research.ibm.com/publications/vector-symbolic-architectures-as-a-computing-framework-for-emerging-hardware)
and [compositional decoding study](https://pubmed.ncbi.nlm.nih.gov/37187162/);
the sparse confidence thresholds and reserve regime test are
this project's own diagnostic, not sourced performance.

```sh
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_research_calibrated_successor.py tests/test_research_algebraic_successor.py
python tools/probes/deep_research_v_calibrated_successor.py --seeds 887 907 --output-dir /tmp/v35
```
