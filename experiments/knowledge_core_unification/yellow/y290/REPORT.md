# Y290 — exact dual-lane archive: physical recurrence preserved alongside decoder event features

Y289 found that decoder-gated zeros often hide nonzero raw recurrent Mesh state. Dropping raw state on zonal-empty frames is therefore inadmissible. Y290 stores both physical raw FP32 populations (128D, all ticks) and native gated projected features (256D, only actual zonal-winning ticks, exact zero elsewhere), preserving the original per-tick winner counts. It does not infer a new factual event, train, or alter the native event gate.

Each independent lane is stored as the smallest of six deterministic reversible representations (FP32 bit-pattern identity, temporal XOR, unsigned modular difference; each with or without byte-plane transpose), then zlib. The choice is strictly storage-size selection, not learned prediction. Exact owner, source pins, encoder, cue/sign/gain and clock metadata are bound with payload and dense-byte digests; bounded decompression and canonical expected metadata reject malformed or stale records. The actual source authority must still be checked by the caller; this is a detached storage codec, not authentication or secure deletion.

Seven existing native captures (Y268 three seeds, Y272 three, Y280 seed21911), **9,248 previously recorded true ticks, 992 trajectories**:
- Exact bitwise reconstruction of 3,551,232 FP32 raw+gated coordinates; all 4,952 nonzero raw recurrent-only frames remain preserved. 992/992 stale source pin and 992/992 corrupted archives refused.
- Complete dual-lane archive: 6,505,727 bytes directly; 6,475,995 bytes under outer zlib transport. Equally scoped dense+zlib 6,864,429 bytes; sparse-gated plus full raw+zlib 6,815,881; independently compressed raw and sparse projected lanes using plain byte layout 6,821,834. Against sparse+zlib, outer transport reduces size **4.99%** (direct archive 4.55%), not the much larger uncompressed projected-only gain of Y275. Metadata and both digests count in all controls.
- Component timing in this one local run: adaptive encoding roughly 1.53 s across 992 trajectories, decode 0.128 s vs separately compressed plain decode 0.112 s. No speed win claimed; storage benefit is modest. Keep optionally for archived exact dual-lane receipts, not live inference or default-on.

Unit tests exercise all six inverses including negative zero, no-zonal-event record, source mismatch, truncated archive, rehashed excessive frame count and nonzero bit pattern at a gated-empty tick. Fresh Y287 captures will contain physical recurrent maps and chemistry for a separate recurrence reproduction audit; no raw reconstruction from guesses is permitted by Y290.

[Code](codec.py) · [Measured receipts](results.json) · [Measurement](measure.py)
