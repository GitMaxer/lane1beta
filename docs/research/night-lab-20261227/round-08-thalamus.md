# Round 08 — Relative TRN priority admission at the actual FO/cortical seam

**Pinned source:** `b8313049d89285f1c2289bab0896d6671bea8397`. Runtime change: one conditional in `ziwago/thalamus/trn.py`, preserving all ordinary arithmetic. No trainer, learning rule, default wiring, chemistry, Flat, checkpoint, main or GPU changes.

## Reproduced contract defect

TRN's documented attention profile is `g_AST,k = max(a_k,0) / max_j max(a_j,0)` for a positive peak, and neutral ones only when the profile is zero/absent. It is explicitly relative / invariant to a global positive scale. The prior implementation instead considered `peak <= 1e-8` neutral. A tiny but representable nonuniform profile was silently replaced by all ones, opening even explicitly zero-priority sectors.

This is not just a scalar unit-test discrepancy. On the real integrated native `life.tick`, reduced Flat 3×32, 64 input sectors, seed 314, sensory vector ones and route lock [0,1], learning disabled, no prior HO feedback:

| Native evidence | Unit profile p | Tiny 2^-30 p, old | Tiny 2^-30 p, patched | Exactly zero profile |
|---|---:|---:|---:|---:|
| Peak priority | 1 | 9.313225746e-10 | 9.313225746e-10 | 0 |
| First gate channel (explicit zero priority) | 0 | 0.13644632697 | 0 | 0.13644632697 |
| Second gate channel | 0.06822316349 | 0.13644632697 | 0.06822316349 | 0.13644632697 |
| Closed sectors | 16 | 0 | 16 | 0 |
| Physical relay L2 | 0.62527555227 | 1.09157061577 | 0.62527555227 | 1.09157061577 |

Here `p=[0,.5,1,.25]×16`. Prior code's tiny profile had the **same full native state SHA as the all-zero neutral profile**, despite the different explicit input pattern. The physical ownership chain is observed directly: `life.fo._gate is life.trn.gate`; each active column's actual `_last_x_ff` has the same 16 closed sectors; FO output and relay norm match the gate under this x=ones, first-tick witness.

The corrected tiny profile now has bit-identical TRN owner SHA to unit p (`db1f5c2c753d2ef91b4c72900d802ea221b3dda30611ff328ee07d982fc55f2d`), bit-identical FO owner SHA, and identical actual afferents to both active columns. Unit p and the all-zero control retain their own prior full state hashes exactly.

**Scope distinction:** the full patched organism's unit-vs-tiny SHA is not identical. The integrated driver separately uses `resample(ast_priority, n_zones)-0.5` as an absolute direct MoE routing bias; corresponding cortical gate weights can differ even under the same locked expert set. This independent pathway is unaffected. The fix is only TRN's already documented relative profile, not a new global AST normalization policy or an assertion that the entire organism should ignore amplitude.

## Minimal correction

```python
peak = a.max()
g_ast = a / peak if float(peak) > 0.0 else torch.ones_like(a)
```

Since `0 <= a_i <= peak` for the clamped positive profile, every normalized component remains bounded without an arbitrary tolerance. No new parameter, controller, arithmetic reassociation, clock transition or synchronization is introduced. Existing near-zero *uniform* and exactly-zero/negative-only profiles are unchanged, as are absent profiles. A real floating-point profile below the backend's representable range has become zero and cannot preserve information; no claims about GPU denormals are made.

## Tests and ordinary parity

- Final targeted gate: **59 passed, 2 skipped, 2 warnings in 3.43s**. Includes 13 new test cases. The two skips are opt-in CUDA tests; warnings are an existing pytest deprecation and a BA44 fixture tokenizer warning.
- Native pinned old-method versus patched-method evidence: **120/120** exact full runtime SHA and physical output/owner receipts across 10 matched CPU schedules of 12 ticks, geometry 2×32, 3×64, 4×32, 5×64, 8×32, seeds 11 and 314. Vary ordinary nonuniform, zero, uniform and default AST profiles, normal native inputs, learning stage, sleep request and route cycling. Baseline function runs on the same actual TRN class; only one threshold differs.
- Relative scale boundary: **72/72** per-step exact full TRN state and gate parity, 12 ticks each at factors 2^-28, 2^-30, 2^-70, 2^-100, 2^-126, 2^-147—all representable on the tested CPU. Smallest tested positive peak (5.6051938573×10^-45), with nonzero subnormal components. Explicit zero sector stays closed throughout.
- Standalone FO boundary-burst/tonic sequence also preserves exact owner parity for scaled profile; avoids relying only on a tonic witness.
- No new experimental learning or language results. No GPU/G3 run or hardware speed claim.

Evidence: `round-08-thalamus-evidence.json`. Reproduce:

```bash
git show b831304:ziwago/thalamus/trn.py > /tmp/round08-trn-baseline.py
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python \
  tools/probes/nightlab_round08_trn_priority.py --baseline-source /tmp/round08-trn-baseline.py
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
  tests/test_nightlab_08_trn_priority.py tests/test_wave38_thalamic_admission.py \
  tests/test_v22_consciousness_thalamus.py
```

## Separate follow-up (not part of this patch)

GlobalWorkspace admits a finite positive effective beta beyond FP32's representable scalar range. Direct actual `compete` at beta=1e39 or 1e300, two orthogonal unit inputs, NE=.3, produces nonfinite slot state, broadcast and residual energy; 1e30 remains finite. On reduced integrated Flat with `gw.cfg.beta_gw=1e300`, actual tick rejects at MetaHead (`gw_broadcast must be a nonempty finite tensor.`) after GW and broadcast have become nonfinite and the life torn-state latch is set. This is an extreme configured-parameter observation, not evidence of ordinary range failure. Future separate work could either explicitly bound admitted beta or derive an exceptional centered float64 softmax with ordinary-path parity and prepublication validation; no GW code changed here.

**E/I/C/R (0–5): 5/3/1/1 ⇒ 13** using 2E+2I−C−2R. Direct actual native physical path supported; impact limited to a nonuniform near-zero input profile (ordinary unsupervised AST fallback remains unchanged); very small patch, CPU-only validation and no new global attention semantics.
