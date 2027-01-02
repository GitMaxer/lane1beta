# G02 — Source-group uncertainty for temporary GOA geometry

G01 demonstrated a failure of naive score threshold selection: zero errors on CAL did not prevent errors on new HAPT participants. A group is an independent source/participant, not a row, window or duplicate witness. This phase implements a simple split-conformal construction over group maxima; related grouped-data motivation: [Dunn, Wasserman, Ramdas](https://arxiv.org/abs/1809.07441). It does not implement their specific hierarchical method.

For each fitted geometry, assign a nonconformity score to the correct candidate. Use `s_g = max_{i in g} s_i` per participant; `q = s_(ceil((G+1)(1-alpha)))`, or infinity if that rank exceeds G. Candidate sets preserve every score ≤ q. Only return a unique geometric candidate when every required role has exactly one candidate: empty or multi-candidate sets do not assert facts. The rank argument concerns group-level coverage under exchangeability of entire groups in the same regime. It does **not** imply correctness conditional on singleton admission, nor coverage under a withheld combination distribution shift. Source qualification and native read authority remain separate.

## Independent held-out experiment

Same 29 HAPT participants, 12 FIT/7 CAL/10 HELD in each split, 4 seeds × 6 omitted ordered transition pairs. Same 3D center and full covariance whitener in both arms. Alpha 0.25, participant-level calibration:

| Method | Held pairs: candidate-set coverage | Held pair singletons | Seen pairs coverage | Seen pair singletons |
| --- | ---: | ---: | ---: | ---: |
| Oriented box | 228/240 | 7 correct / 8 | 1159/1200 | 57 correct / 61 |
| Whitened Euclidean ellipsoid | 231/240 | 30 correct / 30 | 1161/1200 | 144 correct / 144 |

Ellipsoid is again the incumbent. Its observed 174/174 correct singleton hypotheses in these panels came at much lower admission than G01, and is **not** a proof of zero error outside the sample. Group-level complete seen-pair coverage 209/240; withheld pair is a distribution-shift diagnostic only. At alpha 0.10, seven independent CAL groups cannot yield a finite 90% group threshold: all sets become full and singleton admission is 0. This is a useful refusal, not an accuracy gain. Alpha 0.50 admitted 6 wrong held-pair and 32 wrong seen-pair singletons in the ellipsoid arm; do not optimize the alpha on HELD or silently accept stronger claims.

Tests 5/5, including duplicate row non-amplification and exact finite-rank leave-one-score coverage. G01+G02 local tests 12/12. Reproduction from repository root:

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange_integration.test_group_calibration -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_group_hapt --hapt /path/to/uci-hapt.zip
```

No HKB I/O or native evidence. Results `GROUP_HAPT_RESULTS.json` retain every split and alpha. Calibration controls represent a detachable uncertainty operator for future GOA, not a verified fact or final readout.
