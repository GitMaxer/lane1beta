# Round 12 — cold silent voltage capture and exact offline receipts

Base `1c4a760c7f26fe6581be765cecfebda326ebfb00`. CPU PyTorch 2.6.0+cpu, one intra-op thread, no GPU/checkpoint/trainer changes. One narrow capture-path fix and a standalone offline codec, no default physiological or runtime schema change. E5/I4/C1/R1 = 15.

## Verified defect and minimal correction

`CorticalColumn.step` borrowed an effective FF weight whenever voltage or contact evidence was requested. However, the actual default PDSR path does not materialize an effective-weight buffer when no presynaptic input is admitted; with telemetry enabled, the all-post-closed path similarly returns zero before projection. A first cold zero-input physical MoE tick (3×32 neurons, 64 input, seed 314, route [0,1]) raised **RuntimeError: Missing drive-time weight buffer**, while the same nonzero input returned valid empty spike rows. The cold Integrated physical tick also reproduces this failure using the exact prior borrowing statement in its otherwise unchanged method body.

The fix catches missing borrow only where the actual delivered drive has *exactly zero nonzero elements*. It then lends the existing `w_slow.detach()` strictly as shape/device information for the mandatory empty index selection (never as a nonempty contact weight). Any nonzero/nonfinite drive with a missing borrow remains an error. No effective buffer is constructed in the silent path, no new owner attribute is created, and no new synchronization occurs on the ordinary capture path. The default non-capture path is untouched.

Native regression tests exercise zero-input and globally closed telemetry-on cold PDSR for contacts only, voltage only and both (6/6). The actual local buffer remains absent, valid empty direct-contact rows are returned, and the voltage row IDs equal the actual spike IDs even when the direct FF drive is silent. Missing borrow with nonzero projection still fails closed. All later past contributions remain governed by the existing voltage integration function; no clearing of historical attribution.

## What is and is not captured

The current native `ZoneEventFrame.voltage_rows` contains **only spikes**: active-zone dictionary entries include empty IDs for active quiet zones, and now/prior/rotated contributions before soma reset for selected spiking rows. This is not a full voltage trace; a quiet frame does **not** imply zero membrane activity or zero D/A/S observer state. The query observer's full D/A/S contribution arrays live separately and follow only FF-related terms under the observed frozen coefficients. They do not reconstruct the total physical membrane potential. Inactive zone entries are not observed and must not be interpreted as measured zeros, even though `spikes_by_zone` is a dense frame tensor with zero-filled inactive rows.

The standalone codec samples the three actual native **post-step/post-reset physical voltages** `v_d/v_a/v_s` in active zones and the full query-observer D/A/S state at exactly that tick. It separately records the native sampled pre-reset contribution evidence, its original cell IDs, zone spike and participation tensors, active and explicitly unobserved zones. Capture must happen before any future tick. It rejects missing active observation, stale frames and mismatched spike row IDs. The codec uses shape/dtype/raw byte order, per-field SHA-256, lossless zlib, lengths and bounded decoding. The receipt digest compares the complete typed data and metadata roundtrip. Packet SHA must be pinned explicitly by a caller to establish integrity against metadata edits; this is not a signature/authentication protocol. CPU-native byte order only; cross-endian decoding rejects rather than guesses. It is not a new runtime or wire format.

## Actual experiment and storage accounting

Eight genuine Integrated ticks, 3×32, route [0,1] / [1,2] / [2,0], with quiet cold inputs, wake/sleep transition, deliberately evoked native spike control, mixed active-silent/dormant zones. All eight physical ticks produce a receipt, including completely silent active zones. At tick 8 input is exactly zero and current contributions are all zero, but actual native spikes carry 6,211 nonzero prior contribution coordinates: zero input is not zero history. **8/8** exact typed roundtrips. Actual physical frame and runtime hashes match no-observer controls on **8/8** ticks, excluding only explicitly named observer attributes `_query_integration`, `capture_cell_contacts` and frame-only `voltage_rows`, `cell_contacts`, `cell_source_mass` for that comparison. Not an omission from any production integrity guard. Ordinary nonzero-input prior-vs-candidate comparison independently matches **8/8 complete unmodified runtime-state SHA, full frame SHA and receipt SHA** with the observer on in both cases.

Actual measured bytes for the eight-tick receipt sequence:

| Scope | Bytes |
|---|---:|
| physical v_d/v_a/v_s alone | 6,144 |
| full FF contribution D/A/S | 786,432 |
| sampled spike-row evidence including indices | 407,616 |
| all raw tensor bytes including zone spikes/weights | 1,203,360 |
| JSON headers (included in packet) | 30,178 |
| losslessly compressed complete packets | 378,658 |

Full attribution dominates sampled receipt cost. Compression here reflects many zero, recurring and highly correlated fixture values. This is neither a G3 compression ratio nor a measured GPU/long-dwell throughput claim. The actual codec is deliberately offline: it may incur host transfer, allocation, compression and additional reads; no general native capture latency or scalable storage claim is made. A full scientific trace must also collect the other relevant physical fields if necessary, not label this single FF contribution mechanism as all neural voltage or all causal learning credit.

The digest comparison uses the exact raw logical bytes (including signed zeros and NaN payload controls), not numerical tolerance. Incomplete or corrupted payloads and malformed tensor geometry are rejected. No checkpoint writing, optimizer, native model weights or GPU use.

## Reproduction and tests

```sh
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/probes/nightlab_round12_voltage.py
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_12_voltage_receipts.py tests/test_voltage_trace.py tests/test_voltage_physics.py tests/test_voltage_binding.py tests/test_voltage_rollback.py tests/test_cell_contacts.py tests/test_v2_synaptic_transmission_audit.py
```

Actual targeted regression: **58 passed**, including 12 added tests, one unrelated pytest deprecation warning, 8.20 seconds. Exact evidence: `round-12-voltage-evidence.json`. Future run: exact original G3, physical-clock-complete frames, explicit active/dormant and observed/sampled status, bounded storage budget and independent replay/rollback gate. Do not equate observed active-zone full state with hypothetical unobserved dormant-time samples.
