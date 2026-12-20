# V6 A/A-001 diagnostic rescore

Trace SHA-256: `14aab52f2ffedb9c147bf66b2046178d2eea10c8885195375c76888189c618f0`

## Observation

This is one untrained, checkpoint-free, teacher-forced TRAIN sequence (`train:0`, “You walk here.” → “You walk.”), source arm `original`. It is not the V6 paired A/A comparison. No target is fed into the forward path (`target_in_forward=false` at all four positions).

All four spans contain the full 17-tick physical interval. The two zones each have 32 raster cells at each tick (verified raw shape), so the per-position denominator is 17×2×32=1,088 binary cell-ticks. Raw zonal raster counts match the Mesh evidence-ledger spike totals exactly. Observed raster density is 0.64–2.30% in this single response, so this trace is sparse and non-saturated; it is not a population estimate.

Although production generally records `v_s_pre_reset` after the optional metabolic output latch, this V6-001 trace is a fresh fixture where the latch was not enabled: the pinned production source defaults `enable_elif_metabolic_gate=False`, the fixture constructs a new MoE without runtime restore, and the trace records `checkpoint_loaded=false`. The raw source SHA matches the pinned production file. A Torch-free reconstruction of `(v_s_pre_reset > theta_eff) & (refr_before <= 0)` matches the emitted raster at all 4,352 cell-ticks (four positions × 1,088), with zero mismatches. For target subject position 0, all 768 available cells remained subthreshold on k=0–11; the maximum available-cell margin rose from -14.075 mV at k=0 to -0.156 mV at k=11. There were no supra-threshold refractory-blocked cells in that interval. The first event appears at k=12, then 3 events at k=13, 2 at k=15, and 1 at k=16. Thus the silence in this fresh fixture is before threshold crossing, not a refractory or metabolic-latch suppression. This conclusion is fixture-specific and does not apply to a restored organism or a run with the latch enabled. The `token_event` flag marks response-window onset, not a guaranteed onset-tick spike. For the action at position 1 the first event is k=1; punctuation and EOS positions first spike at k=0. The SLL span tick IDs match all 17 captured physical ticks, so the late subject events are included in its feature vector. Reproducible audit: [`audit_v6_001_comparator.py`](audit_v6_001_comparator.py), [`aa_001_native_threshold_audit.json`](aa_001_native_threshold_audit.json).

The recorded inputs do not look like a totally absent signal: over k=0→11, the mean soma voltage rises from -67.045 to -60.811 mV in zone 0 and from -67.050 to -61.597 mV in zone 1, while mean `i_ff` rises from 3.666 to 7.770 and from 2.993 to 6.241, respectively. Mean threshold changes only from about -52.63 to -52.98 mV. These are per-zone averages over 32 cells; they are consistent with gradual subthreshold accumulation, but a single untrained sequence cannot establish why that accumulation is slow or whether earlier firing improves selection.

Terminal integrity checks pass: the run completed without an error, all W/E/T/Z/R initial and final hashes match, `frozen_weight_drift=[]`, no checkpoint was loaded, no learning call occurred, and CUDA was not initialized. The initialized head is 516×6 and entirely zero; all six logits are zero, so emitted ID 13 (“.”) is only the deterministic tie winner. This does not diagnose a trained head or prove an organism quality failure.

## Position measurements

| pos | target → emitted | raster ones / rate | first spike (local k, zone counts) | onset marker k | winner/source ticks | feature nnz / norm | logits |
|---:|---|---:|---|---:|---|---|---|
| 0 | 921 → 13 | 7 / 0.64% | 12, [0, 1] | 0 | 4/4 ticks | 258 / 1.000035 | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| 1 | 2513 → 13 | 22 / 2.02% | 1, [3, 0] | 0 | 10/10 ticks | 516 / 1.000127 | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| 2 | 13 → 13 | 25 / 2.30% | 0, [0, 4] | 0 | 13/13 ticks | 516 / 1.000208 | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| 3 | 50256 → 13 | 14 / 1.29% | 0, [1, 0] | 0 | 10/10 ticks | 516 / 1.000084 | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |

## Same-response pairwise discrimination

Within-one-sequence comparisons only; response positions differ by token role and accumulated context. Raster Jaccard compares flattened binary activity across the same captured ticks/cells. This is descriptive event diversity, not held-out generalization or causal selectivity.

| positions | targets | feature cosine | raster Hamming | raster Jaccard |
|---|---|---:|---:|---:|
| [0, 1] | [921, 2513] | 0.39373 | 29 | 0.0000 |
| [0, 2] | [921, 13] | 0.27441 | 32 | 0.0000 |
| [0, 3] | [921, 50256] | 0.24088 | 21 | 0.0000 |
| [1, 2] | [2513, 13] | 0.69201 | 45 | 0.0217 |
| [1, 3] | [2513, 50256] | 0.60769 | 36 | 0.0000 |
| [2, 3] | [13, 50256] | 0.71025 | 37 | 0.0263 |

## Interpretation and next registered step

The no-checkpoint event path is active from zone raster through Mesh winner/final-source arrays into a nonzero SLL span. The first target’s event is late within the response window, and the exact native comparator trace shows the 12 preceding ticks are subthreshold in the fresh fixture. Packaged replay projected the registered arms on this one passive sequence: `aligned` first diverges at k=11 for zone 1 cell 5. At that site the native margin is -0.155846 mV; the aligned shift is +0.184446 mV, projecting +0.028600 mV and one spike. `band1` shifts +0.046111 mV, leaving -0.109734 mV and no spike. `early`, `late`, `rotated`, `inverted`, and `band1_rotated` also have no first divergence. Replay stops at the first changed emitted spike and does not simulate feedback after divergence. This is a candidate screen, not an observed intervention or quality result. The response selector remains non-informative because W is zero. Exact values are in [`aa_001_replay_projection.json`](aa_001_replay_projection.json).

The registered next step remains V6-002 `v6_disabled`, then V6-003 native observer, on the same seed/prompt; no fitting or threshold/state changes are introduced. Latest light resource check at 10:01:14 UTC failed only the available-RAM floor (5,059,276,800 B versus 5,500,000,000 B); calculated process cap is 2,023,710,720 B and disk/CPU pass; slot 2 remains unused. The required 5.50 GB available-RAM floor and 2.00 GB calculated-cap floor are separate gates.
