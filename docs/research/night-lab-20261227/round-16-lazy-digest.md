# Round 16 — typed native handoff digest and lazy value bits

**Baseline:** `0c79da9d3798c06abfe514c7b555b0cef2665e96`. Scope is `trainer_handoff._tensor_chunks`, existing typed digest, and independent CPU regression. No native anatomy, learning, slot schema or numerical weight policy change.

## Concrete defect

PyTorch tensors may have lazy negative or conjugate view metadata. The logical values are defined, but reinterpretation with `view(torch.uint8)` does not materialize those flags. The historical hash could raise for an otherwise valid real native owner, or behave differently depending on whether a strided reshape happened to materialize the flag first.

Actual native Flat 3×128 fixture seed19 from Round05 (not a fake output): exported ordinary 516×32 SLL projector; represented **exactly the same logical bytes** via `torch._neg_view(-w)` in independent valid backing storage. No value, dimensions, dtype, token IDs, independent ownership or clock changed. Both native `export_native_bundle` and single-slot `export_module` call the real `_runtime_digests` and compare the live owner to the cloned snapshot. Baseline rejects at dtype bitcast:

> torch.Tensor.view is not supported for tensors with negative bit set when converting to a different dtype.

Initial corrected controlled baseline: 14 failing cases, 3 passing (strided paths that happened to materialize). Full runtime digest itself was unchanged because the small projector is cloned in ordinary export, but actual native ownership hash failed. This is a true integration admission defect, not evidence that production G3 naturally has lazy projector views.

## Narrow fix

* Materialize supported lazy real negative / isolated complex conjugate value metadata **per bounded host chunk**, immediately before reinterpretation; never mutate the original or clone an entire large view just to hash.
* Keep the existing logical order, shape/dtype/framing, exact floating payload and signed-zero hashing, omission markers, disjoint owner/anchor tests and version guards.
* Existing ordinary complex64, BF16, signed-zero, integer and strided tensor digests remain supported. Historical special-view regression intentionally expected the conjugate dtype-bitcast error; only that assertion is updated to compare the correct materialized logical hash. Sparse/quantized/unsupported data errors remain matched to the historical oracle.
* **Fail closed** for nonempty lazy complex-negative (even without conjugation) and lazy BF16-negative. PyTorch 2.6.0 CPU materialization itself produces different raw representations depending on shape/vectorization. Observed first complex signed-zero bytes in full strided clone versus row clone: negative `0000000000000000` versus `0000008000000080`; both flags `0000000000000080` versus `0000008000000000`. BF16 lazy neg NaN raw hex in full-versus-16-element chunk clone: `ff7f` versus `c07f`. Do not choose an arbitrary chunk-dependent raw identity. Require the caller explicitly materialize these rare views before fingerprinting. Ordinary materialized complex and BF16 data are unaffected. This is conservative, including finite lazy BF16, until same-bit qualification across layouts is established.

## Actual independent parity

Baseline / candidate retained the same raw source state, non-weight state, payload and normalized source export SHA (only patched runtime-source hash differs as expected).

| field | exact SHA both |
|---|---|
| full runtime | `492d39a3a5904fcd83b9ee84bf16731a11709e7fbcfa2fbfc50222786226931e` |
| non-weight runtime | `53d926a2f71abe0f0fcd036dc6b2bdef4b3e388aced7cbc3abad76a4f93cbf0a` |
| weights | `4e21f8e0592bde1dee6a87e3dca611661b2b27bb9cdf027dbb519723f12514b1` |
| projector | `5372ded9185b1b2a15f5711f6f1d051811442d49a76247f1842eeaf983f64077` |
| normalized export (runtime-source SHA omitted solely for this comparison) | `ff656f92ebf71578da290834e9e3b00367007f77d73dda86352f25143713c45d` |

Runtime source baseline `e3f8d1a67603e7dbce9abd72d552fb75e8ef9059bba2281e39a6b6517a236507`; isolated candidate `ddec40b6f3e69530cc3b73eed192a7bf2b6a1d18d303ada1fc1337f2cf980b26`. Patched native bundle and single-slot both return exactly the same export digest for ordinary vs lazy representation within the same source revision. Verify preflights succeed, pointer/flag/version/physical tick unchanged. Deliberately flip one value through the same lazy owner (no shape/dtype/storage substitution): both exact original verifiers reject; flip it back, same raw state SHA restored. This is proof of admission integrity, **not** qualification of training/staging a lazy owner. No staged updates were applied.

Raw cases cover FP16, FP32, FP64, int16 negative and isolated complex64 conj: contiguous, transposed, expanded, scalar; chunk sizes32/64/1MiB; signed zeros, non-finite bit patterns, repeated references; independently materialized CPU bytes. Host byte chunks remain bounded as before. No GPU test, performance claim or change to GPU dispatch. No G3 or useful generation claim. Extra branch checks per chunk are not claimed as optimization.

**E5 I3 C1 R1 = 13** (2E+2I−C−2R). Actual prior admission failure, exact native parity and narrow supported-case fix; no weakened guard. Rare unsupported lazy ambiguity is explicitly rejected instead of guessed.

### Reproduce

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD:$PWD/tests
/tmp/nightlab-cpu/bin/python tests/test_nightlab_16_lazy_digest.py
/tmp/nightlab-cpu/bin/python -m pytest -q tests/test_nightlab_16_lazy_digest.py tests/test_wave29_handoff_evidence.py tests/test_wave31_trace_performance.py tests/test_trainer_handoff.py tests/test_nightlab_14_native_bundle_ownership.py tests/test_nightlab_14_module_handoff.py
```

See adjacent baseline and candidate JSON evidence. A transient development broad run occurred across edits to source hash (not admissible as parity evidence); final test on frozen candidate source is the authority.

Final frozen candidate broad gate: **113 passed, 1 existing pytest-plugin deprecation warning, 68.44 seconds**. The first 17-case candidate gate was 17/17; expanded dtype cases exposed the BF16 ambiguity above, then the final regression explicitly covers that safe refusal. No unsupported lazy stage behavior is claimed.
