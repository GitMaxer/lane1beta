# Wave37 — reversible native observation and checkpoint ownership

Base: `a18c5f03423eeaf1bc414ccc47d6cdca9fa34d0a`. Controlled CPU fixtures, PyTorch 2.16; no G3, GPU, training, weight export, or demonstrated generation gain.

## P0: a legitimate checkpoint write bypassed rollback tracking

The mmap copy bridge in `evaluation/gates.py::copy_checkpoint_tensor` used NumPy `copyto` on a detached Torch view. This changes persistent bytes without changing the owner tensor's version. The checkpoint transaction deliberately tracks changes to large tensor owners by version for bounded backup/restore. An actual SLL projector (516 × 600, 1,238,400 bytes) changed by maximum absolute 0.341902554, version 0 → 0. An injected late exception left its owner unchanged but its bytes and full runtime SHA changed after rollback.

Mark the actual destination version before writing through NumPy. This also covers a partial failing write. The public mmap runtime-tree restore path can now repair a late failure and retain owner identity. Identical source/destination and empty copies avoid unnecessary version changes. BF16 is not representable by NumPy; the old exception branch silently returned a newly allocated tensor without writing into the supplied owner, and callers could ignore that return. The revised branch copies mapped raw bytes to independent ordinary memory and performs a version-tracked Torch copy into the actual destination. Same-width int16 view preserves noncontiguous BF16 mapping support.

Reference: [PyTorch increment_version](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.graph.increment_version.html), explicitly intended for non-PyTorch in-place writes. This is not a guarantee against arbitrary third-party writes that bypass the documented API.

## P0: telemetry-disabled native generation rollback omitted lazy state

On a real tiny native language generation with telemetry disabled, an injected late exception after the physical language distribution left six newly created `_pdsr_open_rows_deferred` attributes (FF/FB/REC across both zones). Full runtime digest no longer matched its anchor. Include this scalar in Cortex dynamic-state paths, handling both previously missing and previously present values. Same-instance repeated failure tests compare full SHA; ordinary dynamics unchanged.

## P1: native frame validator accepted physically contradictory evidence

An actual eventful two-zone 128-cell native F0 frame had 128 winning cells and 256 spikes. Independently changing a positive-activity winner source to the silence sentinel -1, or changing an actual spike from 1 to 0.5, previously passed the default capture validator. Both reference and experimental packed validators now require binary physical spikes and exact consistency between active Mesh output and the source sentinel. Silence (-1), predictive source (-2), and observed zone sources retain established meanings. Optional exact destination-support validation remains separate. These checks do not prove frame origin or full causal replay fidelity. Updated preexisting synthetic packed benchmark fixture to emit physically consistent evidence; ordinary feature arithmetic unchanged.

For future causal research, preserve exact event evidence before reconstructing credit across time: [EventProp](https://www.nature.com/articles/s41598-021-91786-z) and [event-based delay learning](https://doi.org/10.1038/s41467-025-65394-8) describe distinct precise event-dependent methods, not proven Lane1 algorithms. Origin-bound trajectory/owner receipts and independently measured native intervention response remain research proposals. Reference capture has additional scalar checks; packed uses the existing grouped validation transfer. No GPU performance claim.

## Validation

`tests/test_wave37_native_integrity.py` has 13 regression cases: normal and partial failing versioned checkpoint writes, public mmap runtime restore after late failure, FP32/BF16 mmap ownership/version parity, transposed BF16 runtime-tree restore, repeated generation rollback with and without preexisting deferred telemetry, and real native frame positive controls followed by corrupt source/spike rejection in reference and packed modes.

Focused suite: **91 passed** in 54.17 s (CPU). Command:
```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider tests/test_wave37_native_integrity.py tests/test_trace_capture.py tests/test_wave28_exact_performance.py tests/test_wave34_native_generation_rollback.py tests/test_knowledge_pack_contract.py tests/test_rfnl_rollback_repro.py
```
The exact original G3 checkpoint, language quality, and GPU execution remain untested. No scientific learning semantics modified.
