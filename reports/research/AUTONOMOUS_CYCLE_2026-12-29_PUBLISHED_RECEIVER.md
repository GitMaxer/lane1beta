# Clean published branch receiver
A fresh shallow public clone of the published result commit 8ff3c8fb930b3890f2061416ad217a98500c8eda was inspected after push. Exact commit ID and clean initial checkout confirmed. Independent raw artifact validators on V660, V665, V666 and V667 all reproduced the committed JSON aggregates exactly with no code overlay. The same selected receiver command used for pinned main was initially rejected by pytest because seven named main-only test files do not exist on this research branch; no test ran or failed in that invocation. Do not equate the two test sets.

Missing from the branch:
- tests/test_frontier_dynamic_trust_region.py
- tests/test_frontier_dynamic_trust_region_admission.py
- tests/test_frontier_tdr_ablation.py
- tests/test_train_step_profile.py
- tests/test_deep_research_fixed_rival_protected_bound.py
- tests/test_basal_row_gain_feasibility.py
- tests/test_frontier_causal_stability.py

On the clean published checkout, the 57 existing selected test files (all matching test_deep_research_native*.py plus test_deep_research_v_offline.py) were run: **322 passed**, one anyio pytest deprecation warning, 15.03 seconds. This is branch-local and separate from the independent pinned-main overlay **436 passed + 11 subtests**. Do not add them, treat them as equivalent, or claim full native suite/corpus/G3 qualification. No production files were modified to obtain the branch result. The subsequent receipt-only report commit does not change the tested software.
