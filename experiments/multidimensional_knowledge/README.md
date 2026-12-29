# Multidimensional knowledge geometry — independent first three waves
Base Lane1beta d8bce5d6c5147b59b21cd331584a1efc85435c44. Offline synthetic research only. No native runtime change.

## Hypothesis and evidence
An identity can remain an address in a stable chart, with context in separate dimensions. Same-identity training groups supply weak supervision for invariant axes. This is a linear discriminant-style generalized covariance problem (not a new claim of unsupervised disentanglement). Context-dependent nonlinear interactions require local chart transport. Group membership and context labels are available only in fitting; the inference entry consumes raw observations. Explicit synthetic group-pair supervision is stronger than what the current organism has demonstrated.

Prior inspiration: [TEM, Cell 2020](https://doi.org/10.1016/j.cell.2020.10.024), [Weakly-Supervised Disentanglement Without Compromises, ICML 2020](https://proceedings.mlr.press/v119/locatello20a.html), and [Abstract representations emerge in human hippocampal neurons during inference, Nature 2024](https://doi.org/10.1038/s41586-024-07799-x). Their biological findings do not establish this architecture.

* Wave 01: five seeds, 96 identities x 8 contexts x 3 repeats, 64 identities for fitting, 16 new identities with two observations in one context each, 16 unrelated unknown identities. 12D paired identity projector: new cross-context identity top1 100% additive / 99.70% overlapping / 22.08% nonlinear vs 64D raw 0.18% / 0.48% / 2.56%. Dense supervised ridge identity: 100% / 98.93% / 18.57%. Context learned separately, 100% positive control. Shuffled pairs degrade identity. Training-calibrated rejection is optimistic/mismatched support; not final.
* Wave 02: separate five seeds, learned local chart route, true route never passed at inference; nonlinear fresh top1 53.57% vs paired 19.46%, but this initial threshold was calibrated on fitting identities and is NOT independent. Wrong-route control severe. Wave 03 fixes that issue.
* Wave 03: five fresh seeds, split 48 fitting, 16 independent calibration, 16 fresh test, 16 unknown IDs. Calibration uses same two-shot support protocol and unseen identities, fixed 90th percentile. Consensus local distance MDS chart (12D) vs paired, centered, pooled, one-hot chart. Additive/overlap: 100/99.82% fresh top1, accepted-correct 89.82/89.82%, unknown accepts 0/0.31%. Nonlinear: 62.98% top1 vs paired 22.80%, local pair chart 58.69%, one-hot chart 30.30%, pooled consensus 22.86%, incorrect route 4.23%. Independently calibrated nonlinear accepted-correct 58.15%, **unknown false acceptance 65.57%**, AUROC .7246. Therefore not safe for unknown admission, and not a universal representation law. Context route is 100% in these synthetic worlds; noisy/novel routes remain unqualified. MDS requires overlapping chart identities and quadratic training matrix; no scale claim. 
* Eight deterministic CPU tests pass, including inference-label permutation and fit isolation from nontraining inputs. 5 seeds per wave, exact splits and raw metrics in JSON. No native owner, no language training, no hardware test. Next: route confidence, multi-witness rejection, heldout contexts, incremental chart addition without anchor rewriting.

## Reproduce (NumPy)
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pair_geometry.py --output /tmp/wave01.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python chart_geometry.py --output /tmp/wave02.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python chart_consensus.py --output /tmp/wave03.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v test_pair_geometry test_chart_consensus
```
