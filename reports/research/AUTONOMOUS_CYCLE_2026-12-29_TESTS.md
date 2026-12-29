# Selected regression and reproducibility receipt
These are regression selections, not the complete native suite or current-corpus/G3 release acceptance. Independent detached main receiver pinned at d8bce5d6c5147b59b21cd331584a1efc85435c44 with the research probe/test overlay only; no changes under ziwago compared with receiver. Python 3.12; CPU single-thread BLAS/OMP. The BPE assets are the public GPT-2 vocabulary and merges, not pretrained model weights (asset hashes listed below). Native experiments used independent temporary organisms and real physical source/credit/generation receipts, raw JSON and NPZ. Their independent verifiers are next to each experiment.

Selected suite command in detached receiver with appropriate project dependencies installed:

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_deep_research_native*.py tests/test_deep_research_v_offline.py tests/test_frontier_dynamic_trust_region.py tests/test_frontier_dynamic_trust_region_admission.py tests/test_frontier_tdr_ablation.py tests/test_train_step_profile.py tests/test_deep_research_fixed_rival_protected_bound.py tests/test_basal_row_gain_feasibility.py tests/test_frontier_causal_stability.py

Latest suite following V663 additional malformed-metadata controls: 436 passed, 1 pytest/anyio deprecation warning, 11 subtests passed (15.52 seconds as reported by pytest). Earlier counts are not added to this number. V665, V666 and V667 are actual native pilot scripts with independent raw artifact verification, not new members of this selected pytest count. The V658 incomplete root storage restore remains a negative gate regardless of green selected tests.

Asset SHA-256:
- vocab.json: 196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783
- merges.txt: 1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5

Separate fresh published branch check: [receiver receipt](AUTONOMOUS_CYCLE_2026-12-29_PUBLISHED_RECEIVER.md), 322 branch-local selected tests and exact V660/V665/V666/V667 aggregate recomputation. Not the identical main-overlay test inventory.
