# R16b strict frozen-source numerical guard — detached companion

Historical donor preserved byte-for-byte, SHA256 afe69be4fc41654082a8bfb92e15bd2887ad2e22d0ce7813f99ae7aaea82603e, at Blue 173efbc2080f1efd28bf517e39b353563834fc3d. This new file does not change original R15/R16/R16b research results, runtime, native learning, default behavior, or any source/semantic/output authority.

Two reproducible caller-supplied malformed/altered fixture counterexamples in original reusable class: an inactive NaN escaped the active-only guard and contaminated all eight dense fallback scores; mutable public sparse weights changed a +1 score to −1 while the reference matrix remained unchanged. The actual R16b replay checked all 193 features finite within ±1 and frozen weights independently before invoking the class, so these do NOT invalidate the historical result.

Companion: strict FP64 shape exactly 8×193; owned immutable byte-backed matrix, sparse indices/coefficients and precomputed bounds, full source copy and complete finite domain check including inactive coordinates, explicit finite nonnegative threshold, fail closed invalid input and nonfinite output, outward conservative decision interval for signed zero, strict 1e−8 and CAL threshold. If any relevant boundary may cross, use the same exact dense matrix arithmetic on that owned input; more conservative fallback allowed. Normal Python immutability, not arbitrary-process memory isolation. No source authorization or deployment-speed claim.

Reproduce from the research directory in an environment with the existing NumPy dependencies:
```
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest -v test_precomputed_sparse_guard_strict
```
Actual independent tests 7/7 PASS (0.962 s test body): 810 seeded finite decision comparisons, all dense fallbacks exact raw FP64 bytes, immutable caller-mutation controls and malformed source/threshold/matrix refusals, 384 actual frozen R15 source-feature records from 24 inventories using a fixed unrelated synthetic coefficient matrix. These 384 source records are NOT R15 archived trained predictions and are not an acquisition test. The complete original trained R15 gzip archives are not in the selective materialization; no numeric regeneration claim for them.

Separate raw R16/R16b receipt join independently verified all 55,584 records: 288 matrix/plan pins, 55,296 source read records, 46,080 scored, 12,796 authorized, 9,216 missing-context abstentions, 911 dense fallbacks, 2,156 raw bit-exact results, maximum reported sparse error 2.6645352591003757e−15, exact operation counts and reference/returned SHA correspondence. Joined gzip SHA256 R16 5d6b0baf88bd09114892aa47dd139f33caf006bb9d06c92f6cb2428e6aafcf10 and R16b 385933102d03a6dd91a917cc7412bc7ec8db43fd6e202d8c85842d21e5c053ff. This is historical receipt replay, not rerunning trained coefficients or the new companion on those unavailable model bytes. No native owner or GPU.

Files:
* precomputed_sparse_guard_strict.py SHA256 4b13446772522b2d0dbdc2cd270e7e7e420fcc343b5fa1c60803483554245c3a
* test_precomputed_sparse_guard_strict.py SHA256 a13e0e1b67604be3ff41511570391c0cb0cef29fb9ddca8b39789da028583105
