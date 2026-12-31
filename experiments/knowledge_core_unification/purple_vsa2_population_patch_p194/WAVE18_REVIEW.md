# Wave18 independent audit of P194

Exact integrated baseline `71b25377522fa0ae8b27dd7034582876d52f50f7`:
`ziwago/cognition/language/scalable_events.py` SHA-256
`66ba76cfb46fe1bef3d12243f7bfda17d9f565679685207e5018dd21c35f471a`.
This is exactly the donor P194 patch base. Applying the patch to an **isolated**
copy yields `882d24ab65981967503187fc832d9ba7b10fcbc1bbff23f07e115bdf30055858`.

Native `coincidence_sll.py:385–387` applies normalization of population
features when norm > 1e-6; scalable forward and local VJP lack it. The scene
read is before the final normalization in native, but it reads only [:128],
and scene_credit appends derivatives only to [:128]; it is independent of
population normalization. The patch also preserves zero/subthreshold behavior.

CPU Torch 2.9.1 on existing `test_scalable_events.py`, `test_scalable_credit.py`
and `test_scalable_scene_replay.py`: baseline 13 pass/15 fail; patch 26 pass/2
fail. All scalable forward and scene replay checks pass after patch. Two
existing FP32 finite difference tests (normal and role-product continuation,
7 ticks) still fail: derivative 0.0001499981736 vs central difference
0.0001536682103, absolute difference 3.67004e-6. No test tolerance was changed.

A separate FP64 autograd oracle reconstructs the native event formula from the
existing source/afferent frame inputs; 12 cases (3/7 ticks, onset/continuation,
normal/role-product/scene). Across 36 full E/T/A gradient comparisons, maximum
relative norm error **3.6902e-7**, maximum absolute coordinate error
**3.9115e-8**, forward feature max error **1.0196e-7**. The two remaining FP32
finite-difference failures are not suppressed; the mathematical derivative
matches the independent reference, but this is not full G3 or CUDA parity.

Reproduce: copy the baseline `ziwago` tree into an isolated folder, apply the
adjacent patch with git apply, place this copy first on PYTHONPATH and the
original tests directory after it, then execute `wave18_adjoint_audit.py`.
The script imports the original test fixtures (not modified) and emits the
machine-readable result. Neither runtime nor default changes are part of
Wave18. Candidate is a narrow correction proposal for a separately planned
runtime maintenance cycle after exact native/GPU tests and the remaining
finite-difference discrepancy have been adjudicated.
