# Wave15 — real low-rank residual relation memory

Detached research on Wave14 base a56e3ca. No native runtime, Flat, MESH,
physiology, HKB authority, training defaults or vocabulary changes.

## Mechanism

Represent the learned action on a real 256D or 512D state as
`y_hat = x + (x @ U @ R_context,role) @ U.T`. U is an orthonormal rank-r
residual subspace (Theta), learned once by SVD of independently scoped
calibration differences Y-X. It is not a planted permutation, known
coordinate assignment, or answer catalog. Each role/context obtains its
own mutable real-valued r×r residual operator R from independently paired
observations (M), ridge regression in the fixed subspace. The complementary
coordinates are preserved. Distinct scopes and roles can act in
noncommuting order. This implementation fits a general small real linear
map, not just orthogonal rotations or diagonal phase multiplication.
It does not represent every nonlinear relation.

`Memory.acquire` copies bounded external pair arrays, refuses duplicate
source/group/cue within a relation, and prevents acquisition from basis or
validation groups. `revoke` invalidates that exact owner certificate.
A newer revision of the same source/group can be acquired only after
explicit old revision revocation; it is not an implicit new independent
group vote. Other owners' state and frozen Theta remain unchanged.
A source receipt here is a **declared experimental binding**; source/group
independence and external origin are not authenticated. No witnessed fact,
fact mask, token, identity or execution authorization is supplied by a
prediction.

Admission requires independent validation groups, sufficient rank,
fit and validation squared error ≤10% of the identity-residual error and
worst per-example relative error ≤.4. Failed revalidation removes the
cached candidate. The current context/role is keyed explicitly. At read
time, empirical norm and ridge leverage support gates may abstain from
outlying inputs. Every inference uses the current memory/Theta pins and
can compose through an explicitly inferred intermediate. These are
empirical domain gates, not formal arbitrary-input generalization proofs.
In particular, a plausible but mislabeled context can still yield a
wrong prediction; source-qualified scope remains an upstream obligation.

## Results (NumPy 2.3.5, CPU)

Seeds 814051 and 814069, real widths 256/512, rank 8. Four separate
role/context operators per model, unknown shared residual subspace. Basis
calibration uses 16 independent pairs per role/context, M fit 32, validation
24, and 48 independently drawn held queries per context with genuine
two-hop composition (384 total across seeds/widths). Test input is a vector,
not a target, intermediate ID or expected result. The synthetic generator
creates independent orthogonal maps on an unknown rank-eight subspace,
which matches the residual-model family; no general world model claim.

| Clean held composition | Correct / 384, relative squared error < 1e-6 |
|---|---:|
| Mutable low-rank residual memory | 384 |
| Direct low-rank table with same learned U and identical observations | 384 |
| Unrestricted dense linear residual ridge, same M examples | 0 |
| Dense ridge including matching basis calibration observations | 0 |
| Reversed order (true maps) | 0 |
| Identity | 0 |

Low-rank memory accepted 384, wrong 0, refused 0, relative squared error
3.66e-17–5.22e-17. Direct low-rank result differed by at most 4.72e-16,
therefore gains arise from learned structure and shared-scope prior, not
the storage wrapper or width itself. Dense ridge relative error was
.125–.168 on the same fit data, .064–.081 with additional calibration
examples; it is underdetermined at these sample counts. This control is
not evidence against a well-regularized dense model with comparable prior.
True reversed order error was 1.03–1.49. Random equal-rank basis and
shuffled-target controls admitted 0/16 operators each. A new unsupported
orthogonal residual subspace was denied in 4/4 worlds. All four revisions
relearned the changed relation while the protected role/context and Theta
remained exact; source support stayed 32. Unknown contexts and excessive
input norms were denied 4/4.

**Noisy transfer to a different operator family.** New calibration sees
only orthogonal rotations with noise sd .001 (total-vector normalized).
M then learns nonorthogonal shear/stretch maps (I+A, ||A||₂=.5), fit and
validation noise sd .01, 40 fit and 24 validation pairs/role. Held two-hop
targets are clean and independent, 192 total. Correct 192/192 at relative
squared error <1e-3, 0 wrong, 0 refused. Mean relative error
5.12e-6–3.34e-5; reversed order .0699–.1206. Nonlinear sign-cross-term
control admitted 0/4. This expands the demonstrated algebra beyond
phase/permutation, not to arbitrary relations.

## Cost and limitations

For rank 8 and 256/512 real width: numeric Theta 16,384/32,768 bytes,
four current certified matrices plus inverse Gram matrices 4,096 bytes.
After 32 revoked same-source revisions, active witness numeric payload
524,288/1,048,576 bytes; historical numeric payload 655,360/1,310,720
bytes. Counts omit Python objects, IDs, receipts and validation metadata.
The direct rank-eight comparator has the same numerical action; no
storage, latency or capacity advantage over it is claimed. This research
owner recomputes statistics from active witnesses and retains historical
pairs; no persistent codec or production index. Receipt identities are
process-local declarations, and no integration with HKB or actual native
sensor data has been qualified.

Run:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_residual.test_residual
```

All three focused tests passed in isolated in-memory Python execution
(2.131 s). Full integrated checkout smoke remains necessary.
