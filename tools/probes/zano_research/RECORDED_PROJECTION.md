# Recorded native Flat qualification for Wave43 raw zonal-row reuse

Wave43/44 research source 879403ffed526bb08a03b2e149f833bfdffc9c7e
and main requalification 5abf6fb8920b6b1e00dad415f259095fef426ba6.
Uses the exact Wave42 native source guard (full moe_cortex.py SHA256
a9cd763f37ffac5358b02b9500a2e0274910d9a7a5b98aa84eabd3a0dbad17b8).
No native runtime/trainer changes, C extension, live acceleration, topology
evolution, hidden input or production activation.

## Why this scope

The interesting Wave43 mechanism is reuse of the **raw zonal projection**
when an individual zone's FP32 spikes are exactly unchanged across native
ticks. That alone needs no held chemistry, frozen ACh/NE, or assumed recurrent
fixed point. The detached candidate uses the exact native integrate Python
code and a private copy of its globals, substituting only its raw projection
helper. All native validation, local ATP/ADO, NE surprise, release, competition,
recurrence, trace updates and telemetry execute on every recorded tick.
The projection helper remains the native ordered scatter and is called
with actual dirty rows, including signed-zero bit changes. Raw graph storage
is frozen per segment; changed graph/source state or clock discontinuity
starts a separate native replay segment. No incremental subtract/add,
clamp approximation, or inference that a live owner will become held.

Recorded inputs, every actual frame and the complete native Mesh before/
after states come from the original native call, not from the candidate.
Native Full replay independently compares against these recorded frames and
owners; then cached replay must be raw-bit equal to Full on every tick.
The recorder is explicit diagnostics on an isolated disposable owner, not a
production callback: its own instance observer is removed after capture,
and only the established read-only Flat learn/SWS suppression wrappers are
omitted from detached replay (they are not used by integrate). No callback
is supplied to the optimized candidate and no replay state or logits are
installed in the actual organism. Cap 256 calls, geometry at most 16×1024
with fanout 8, 64 MiB retained tensor-payload cap (not peak RSS; preflight
and temporary clones also consume memory). Partial capture is marked
incomplete; only complete prefix calls can be qualified.

## Reproduce

From repository root, one-thread CPU. CI tests need only the ordinary tiny
native fixture, including actual native Flat generation and strict rollback:

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_zano_recorded_projection.py

Optional actual full constructor with **public** GPT-2 BPE assets (not a
private runtime root; the tool validates exact hashes and copies only the
two public files into a temporary fresh root):

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tools.probes.zano_research.audit_recorded_projection --assets /path/to/assets

Native full constructor in small 4×256 geometry: seeds 71/83, two original
English prompts; four untrained native greedy generations with 17 registered
candidate tokens (not full vocabulary) and eight continuing actual native
sensory windows, all eventful. **48/48 actual Mesh frames and complete
owner states exact**, all six strict anchors restored. 0/42 adjacent pairs
hold every recorded physical input field except tick. Separately, **0/42**
adjacent pairs hold the actual effective forward field and recurrence retention
(raw spikes, clamped zone weights, actual local/NE/release gains and retention);
this excludes irrelevant DA/NMDA/load differences from the comparison. **14/42**
adjacent pairs hold all raw zonal spike rows, with partial-zone stability in
the other transitions. Wave42's held-input qualification therefore does not
apply to this panel (telemetry is also enabled). Yet only 92/192 native raw
projection rows are needed (52.1% fewer), separately
40/64 rows in free generation and 52/128 in continued sensory windows.
Actual native NE gain was neutral on this panel; the synthetic adversarial
control exercises changing nonneutral NE, ATP/ADO, signed zero, duplicate
contacts and selective eligibility capture. Actual free finish reasons:
three token budget, one untrained EOS. **No language quality claim.**
Single-pass isolated timing includes negative cases; fewer rows do not imply
a robust wall-time or live G3 gain. This is new real-input incidence evidence,
not a substitute for full integrated qualification.

## Research branch evidence and limits

GitHub Actions run 52181992698 CPU audits green.
Wave43 artifact 18004862608 SHA256
61e4733f0a6ac70c1f2fbedefb2fc51206137fc7032afbc8dca577da55c99b65:
1,032 unique frame comparisons and 21 endpoint repetitions. Aggregate
one-seal native Full 0.561220 s, simple event edges 0.444653 s (~1.26x);
more complex recurrent/adaptive paths 0.466576/0.494339 s, slower than
simple edges, so don't assume the extra scheduling helps.
Wave44 artifact 18004771814 SHA256
5813ee21725e08db5d7aac610a0b3f22a1ed58089c74a75629dbccd402c7b266:
1,128 unique frame ticks, 24 endpoint repeats; fixed-graph aggregate native
Full 0.555797 s vs fused dense 0.237832 and fused indexed 0.239403 s.
The reverse incidence adds no aggregate gain over fused dense; one-time
private compiler build 0.106292 s. Keep C/ctypes fusion and rewiring in
research pending stronger admission. Linux x86 binary32 only, no live
compiler, default dynamics or wiring activation here.

Remaining issue #17: actual full G3 (including integrated learning/rollback
and real event ownership), trained full-vocabulary sustained generation,
CPU/GPU parity and real whole-organism timing/peak memory. Never treat a raw
row counter as skipped physical ticks or proof of native energy savings.
