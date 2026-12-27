# Round 09: Fisher anchor reserve arithmetic and refresh transactions

Exact baseline 6a96b858cf2ecc0ca84bc3a9ee229e640f9ae02f, CPU PyTorch2.6.0. Focus existing `SparseFisherAnchor`, independent from DCC and ACL. This regulator is enabled by default in the dendritic readout's local learning owner; Flat calls dendritic batch imprint only when `learn_dendritic` is enabled. No claim for unified-only Mesh generation or current G3 checkpoint occurrence.

## 1. Valid convex reserve update fails on an overflowing numerator

Native current proximal pull computes T(w)=(w+g*a)/(1+g), where g=eta*lambda*F is nonnegative. Provided g, old weight w and anchor a are finite, the mathematical update is a convex blend; multiplying g*a before division can overflow even when the final weight and displacement are representable. Existing guards correctly reject nonfinite results, but this intermediate overflow is not a mathematically invalid update.

Reproduction: load a valid public Fisher state with one contact (0,0), importance 1e308, anchor 4, decay .9. A 2×2 FP32 bank of ones, eta=lambda=1 should produce contact4, displacement3. Baseline throws result overflow for both contiguous and strided bank. Also reproduce on the actual native `DendriticPlateauMatrixReadout(8,16,max_pos=4,seed=3)` with eight token columns, that same loaded Fisher ledger, eta=lambda=1, active dendritic row0, q=ones/sqrt(8), target0. Native `_learn_readout_token` updates Fisher importance to 9e307 and advances w_dend_out (observed contact 0.002941197), then baseline throws at the proximal pass. Raw owner SHA changes despite raised error. This deliberately extreme but admitted checkpoint ledger is not evidence that naturally observed FP32 gradients generate 1e308 importance.

Minimal fallback: preserve historical formula exactly if the ordinary vector/scalar result and its physical dtype/displacement are finite. On the rare nonfinite intermediate with finite contact gain, compute anchor + (old-anchor)/(1+gain) when difference is representable; otherwise compute the two scaled terms old/(1+gain)+(gain/(1+gain))*anchor (opposite-sign extreme difference). Replace only nonfinite candidate entries, revalidate final materialization and displacement before any write. Retain the existing excessive gain rejection and atomic staged failure (including unrepresentable physical displacement). The native readout fixture now completes, restored contact4, valid stats. This does not generally make all native learning errors transactional; it fixes the concrete numerical boundary.

## 2. Refresh can publish invalid/partial ledger

`refresh_anchor` previously writes each contact before reading the next. With two valid stored contacts, a too-small bank changes the first anchor then raises at the second, and NaN/Inf selected values are stored without rejection. New staged bounded gather validates contact geometry and all selected finite values before updating any anchor, preserving insertion order, signed zero, and valid float materialization. No caller/clock/learning rule is added. Current source has no automatic live call to this explicit refresh API.

Refresh removes per-contact host extraction. CPU synthetic representative bank geometry 256×50,257, 4096 unique protected contacts, 8 alternating repetitions×20 calls, two threads. Median baseline33.48093ms, candidate8.78699ms (**3.81×** isolated refresh), exact complete ledger SHA 9caaf82681d10d3e9c361876273da4b5122d7bf6972cbe848e77a4acdff96d98. Shared-host timings vary significantly; report raw repetitions in adjacent cost JSON. Not a full readout or GPU speedup; no claim of benefit to regular ticks (explicit refresh only).

## Testing

- Dedicated baseline 12 failures / 4 passes. Candidate **16/16**. Decimal convex reference for FP32 and FP64 values, contiguous and strided banks; real native readout receipt; genuine overflow guards; refresh atomicity and signed zero.
- Focused suite **47 passed in 6.14s**, including native Fisher learning integration and previous Wave39 atomic overflow regressions.
- Five ordinary `_learn_readout_token` calls with actual local readout, target sequence 0,3,5,1,6; complete raw readout runtime SHA, returned-stat SHA, Fisher ledger SHA and weight SHA exact at each step (20/20). Follow-up refresh ledger SHA exact; complete parity JSON bytes SHA-256 05735b7f18046d06caad877795aaae741a1e3265a6840593cb9870aeb1e11181.
- No physical checkpoint, GPU, external trainer or language generation experiment.

Commands on exact respective checkout:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. /tmp/nightlab-cpu/bin/python tests/test_night09_fisher_reserve.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /tmp/nightlab-cpu/bin/python -m pytest -q tests/test_night09_fisher_reserve.py tests/test_v21_local_fisher.py tests/test_wave39_local_regulator_integrity.py tests/test_parts_review_fixes.py --tb=short
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. /tmp/nightlab-cpu/bin/python tools/probes/night09_fisher_refresh_bench.py
```

Priority (2E+2I−C−2R): finite convex fallback E5 I3 C1 R1=13 (native local reserve path, exceptional restored numerical range); staged refresh E5 I2 C1 R1=11 (explicit API only). Preserve ordinary outputs and state exactly; no default policy change or broader retention claim.
