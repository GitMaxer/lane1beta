# Round 10 — record_credit must preserve physical token exposure identity

Base 801dbae4789897b401818626866c82b080418c0c. CPU PyTorch 2.6.0 one thread. **Rank E5 I4 C2 R2 = 12**. Actual native memory/credit admission flaw, not a change to learning or replay chronology policy. Rank includes additional receipt verification and conservative dtype checks.

## Actual defect

Previous Round04 strict SWR chronology quarantines impossible jointly contradictory source/trajectory step-clock attestations. This finding is different: IntegratedOrganism.record_credit checks contiguous current physical ticks and exposed column union, then reads mutable _last_x_ff and _last_s without comparing them to the actual captured frame. Production Coincidence requests zone_afferents. Real two-window recovery with forced physical route [0,1] then [1,2], ticks 1,2, exposes an earlier-only zone0. Same-clock overwrite of any zone's native afferent, or different organism with same tick/zone IDs and different input, was accepted and queued as if it were the observed physical evidence. Malformed provided capture shape was ignored. The true token cue in MoECortexOut.presented_input was also ignored by queue admission, so a different finite input could be stored for future tagged replay.

The hippocampus-only branch does not require current token loss. In actual native dwell, earlier-only zone0's last active frame has zero spikes. Overwriting same-clock _last_s to ones leads baseline record_credit(loss=None,store_hippocampus=True,language_episode=...) to store a **fake observed cortical trace of sum32** instead of the captured sum0. Boolean output zone identity False also aliases column0 despite valid frame identity.

## Candidate

Validate the latest captured active frame per exposed zone (never substitute later inactivity/earlier capture), compare actual observed afferent and spike content to current credit buffers, and reject contradictions before any durable queue insert/eviction or episode write. A valid native presented_input requires the exact queued cue bytes. Explicitly claimed mesh-presented receipt with absent input is invalid. The optional afferent capture genuinely absent from legacy callers retains the existing fallback; legacy outputs without frames retain compatibility. No new persistent snapshot or owner token, no alteration of replay weights, cortical trace reduction, priority, SWR selection, transition rule, physiology or trainer.

For same dtype, compare exact bytes including signed zero. If frame storage dtype differs, require an observed→live conversion that roundtrips exactly and compare live bytes, never round live values down for a potentially ambiguous match. Actual CPU BF16 autocast native fixture captures/live afferents FP32; exact lossless widened captured FP64 accepted; narrowed capture unable to represent live FP32 rejected. A matched content receipt is not a cryptographic proof of organism owner: foreign same-clock same data cannot be distinguished solely by these checks.

Validation flags join the existing per-device grouped finite checks; no added per-zone host synchronization. The only extra per-zone work is bounded row metadata/byte comparison, with no frame-history clone. Mixed dtype may allocate a bounded comparison row. No GPU measurement.

## Evidence

- 12 focused native cases: **9 baseline deliberate fails+3 controls pass → candidate 12/12**. Actual earlier-only/last-active afferents, wrong same-clock owner with different physical input, malformed frame, actual presented cue, narrowed/widened dtype and BF16 autocast, hippocampus-only mutated spikes and aliased output zone, valid absent optional captures and genuine traces.
- Same-owner exact baseline method source versus candidate A/B, restoring full actual native runtime anchor between calls: **11/11 complete raw parity**. FP32 and CPU BF16 native two-window cortical credit, combined HPC+credit, no-loss hippocampus-only store, absent optional capture and lossless widened capture; actual language output exact cue. Raw entire post-runtime SHA, replay/episodic owner SHA, queue priority, every cue/afferent and stored cortical trace byte, output SHA, return value match exactly.
- Larger targeted regression gate was still running when this initial record was prepared; completed count will be reported independently after collection. No failures observed in its first 74 cases.
- No push/main/GPU/checkpoint/official trainer changes. This guards observed content consistency, not a new strict chronology protocol, not all historical output identity, and not an assertion that G3 has exhibited this fault.

Reproduce with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_10_credit_frame_owner.py. Paired raw evidence round-10-memory-credit-evidence.json; exact same-owner baseline/candidate runner round-10-memory-credit-repro.py from candidate repository root with baseline ziwago/organism/integrated.py path as argv[1]. Digest covers compact sorted JSON of ordinary_shared_records.
