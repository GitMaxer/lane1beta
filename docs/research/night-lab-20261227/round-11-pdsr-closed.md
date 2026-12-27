# Round 11 — PDSR closed-channel arithmetic

Baseline `faa4ace382e2586f7304dc8d6f8a7d608ce16875`. CPU PyTorch 2.6.0+cpu, one requested intra-op thread. **Diagnostic only.** No core code, default dynamics, telemetry, effective-weight cache, snapshot/schema, GPU or trainer changed. Rating E5/I3/C1/R0 = 15.

## Falsifiable finding

PDSR `GenesisSynapse.drive_pdsr` multiplies its projected drive by each sample's post-gate. Finite accepted input and finite weights can overflow a closed row's arithmetic: IEEE-754 `0 * Inf = NaN`, contradicting the documented silent gate. Telemetry compaction removes columns/rows closed for **all** samples, but a row open for another member of the batch is still projected for the closed sample. This does not require corrupted/nonfinite source tensors. It is an extreme-input boundary, not evidence that a trained G3 encountered it.

The probe exercises the actual native `cortex.column._column_drive`, without replacing the effective weight, matrix multiplication or gate logic. Two samples, eight pre/post rows, four-row blocks, deterministic all-present mask, unit resources, signed finite weights. Sample zero drives `x[0]=3e38`, the negative-weight row (-2) is closed; its positive open rows use 1e-38 weights and remain finite. Sample one drives x=1 with the complementary post gate.

| Case | Legacy nonfinite closed rows | Sign-preserving selection |
|---|---:|---:|
| mixed batch, telemetry off | 4/8 | 0/8 |
| mixed batch, telemetry on | 4/8 | 0/8 |
| rows globally closed, telemetry off | 4/12 | 0/12 |
| rows globally closed, telemetry on | 0/12 | 0/12 |

All open outputs remained finite, with identical open-byte digests and identical gate digests for all controls. The globally closed telemetry-on rows are not computed at all, as expected.

## Why ordinary masking is not byte parity

With finite drive x=1, both telemetry modes produce four negative zero closed outputs (raw int32 0x80000000) and four positive zeros. Replacing multiplication with plain `torch.where(gate, drive, zeros_like(drive))` erases all four negative zeros. The offline counterfactual instead selects the original open value or signed zero via:

```python
torch.where(gate, drive, torch.copysign(torch.zeros_like(drive), drive))
```

This preserves every finite ordinary output bit (including signed zero) and leaves open nonfinite values unmodified; no hiding open overflow. Unit pointwise FP16, BF16, FP32 and FP64 tests verify this property on CPU. The counterfactual uses the native method body with only its three final masking statements substituted for the duration of a controlled context, then restores the original method. No owner/schema change. On actual Integrated physical schedules (3x64, seeds 11 and 314, 12 ticks each, first tile explicitly closed, training and sleep transition), **24/24** raw runtime state and output digests match. This covers the actual user physical path, but not exact G3 or T4.

## Cost and decision

Actual native projection was timed over two alternating runs (6 rounds × 30 calls per arm per configuration, B=1/8, n=256/1024, 12.5% active pre, 25% open post). All 3/3 comparisons preserved the complete output/gate/borrowed-weight digest. Final legacy/signed medians were 1.926/1.054 ms (256,B1), 4.774/4.104 ms (256,B8), 13.730/13.347 ms (1024,B1). Earlier ratios were 0.977,0.853,0.884 versus final 0.547,0.860,0.972. The large drift and standalone gate timing IQR (recorded in JSON) show severe concurrent-host scheduling noise. These observations cannot establish any throughput gain or regression. Additional GPU kernel launch and memory traffic unknown, so no default change warranted during this round. Plain row compaction also changes closed signed-zero bytes and may change open GEMM arithmetic with different shapes; no blanket substitution.

Next gate for any production proposal: exact G3 CPU/GPU native probes with accepted physical-range and exceptional input cases, telemetry and mixed sample closure, all raw SHA and clock/eligibility invariants, isolated stable timings, peak memory and actual device-specific fusion. Do not repair this issue by censoring open nonfinite values or changing the scientific dynamics.

## Reproduction

```sh
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/probes/nightlab_round11_pdsr_closed.py --parity --benchmark
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_11_pdsr_closed.py tests/test_pdsr_projection.py tests/test_v2_synaptic_transmission_audit.py tests/test_column_accelerator.py
```

Actual targeted regression: **44 passed**, including 11 new tests, one unrelated pytest deprecation warning, 20.41 s. Evidence JSON includes actual open/gate/state SHA, raw output bit patterns, both full 12-tick native parity sequences and timing distributions. The new tests document the reproduced legacy boundary; they do not assert that a production patch has been installed.
