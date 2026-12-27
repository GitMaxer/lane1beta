# Explicit CPU private generation snapshot budget

`Ask-to-Test` (`3b8810a`) observed lower latency for an uncompressed transient
native evaluation image, at a substantial extra RSS cost. This candidate keeps
stock compression by default, and confines the optional exception to **one CPU
read-only evaluation, actual greedy native generation, and a caller-set live
uncompressed payload allowance**. No physics, decoder, training, public
checkpoint format or default beam search is changed.

```python
from ziwago.cortex.generation_snapshot_budget import GenerationSnapshotBudget

policy = GenerationSnapshotBudget(max_uncompressed_bytes=384 * 1024**2)
with core.evaluation_context(generation_snapshot_budget=policy, strict_content=True):
    response = core.pure_neural_generate_response(prompt, max_tokens=8)
print(policy.report())
```

The allowance covers only unique, previously codec-eligible, independent dense
CPU FP32 synapse clone storage. It includes overlapping live images and retained
tracebacks/views, reserving their complete payload **before** materialization.
If the whole eligible payload does not fit, the snapshot uses stock compression.
Other allocations (full evaluation before-image, disk backup, compression,
restore working space, Python/allocator overhead, live cortex) are outside this
accounting. The allowance is not a process RSS cap or a performance guarantee.
`0` retains codec behavior; use a fresh policy for each explicit top-level
scope. Report fields count snapshot decisions and live/peak payload reservation,
not scientific or energy evidence.

The lease belongs to the exact core and cortical owner, synchronous thread and asyncio task,
active no-grad evaluation and one generation invocation. Explicit non-greedy,
foreign shared cortical owner, GPU/mixed-device and nested explicit requests
are rejected before imprint. Optional unpacking allocation/accounting failure
falls back to the stock codec. Existing ordinary nested same-owner evaluation is
permitted. Stale copied contexts cannot resurrect either the opt-in budget or
the private packing lease. Unsupported tensor storage/alias geometry takes the
old packed path. Version guards, disk authentication, shared identity, pending
credit admission and restore algorithms remain unchanged.

CPU tests use the real native 3x128 generation entry point, lowering only the
private compression cutoff for the small fixture; the separate codec test uses
the actual 1 MiB cutoff and exact byte oracles, including signed zero/NaN
payloads and retained view lifetime. No claim is made for private G3, CUDA, or
full-size acceleration until separately measured on identical anchors.

Local CPU gate: 17 dedicated + 20 existing native rollback/version/content
contracts passed. Six matched stock-default live/evaluation scenarios on three
tiny seeds reproduce identical free response receipts (latency excluded) and
identical state under the probe's narrow projection of existing process-local
apical `memory_stamp` pointer values. Raw post-generation SHA differences are
retained by the probe (not claimed cross-process equal); each same-owner
rollback restores its own exact unprojected runtime SHA. The active opt-in
stock/zero/large/limited comparisons are all on one owner and unprojected state
and raw decision receipts agree byte-for-byte, apart from wall latency.
Reproduce stock parity by executing `tools/probes/generation_snapshot_budget_default_parity.py`
from original and candidate checkouts (`PYTHONPATH=.:tests`, one torch/OMP/MKL
thread).
