# HDC216 — indexed exact per-lesson native W snapshots

Original actual HDC174 common A plus 12 private teacher lesson W pins, 67 actual scored updates recovered bit-exact. All 13 actual full W digests and complete compact snapshot values verified in each stride format. Four explicit seeks at indices0/4/8/12 exact per mode. External archive SHA, exact complete parent/checkpoint index, bounded frame payload and body digest, original W pin after every decoded frame; skipped payloads covered by archive SHA but not semantically decoded until verification. Final component test rejects rehashed wrong parent, truncated/trailing frames and unregistered copied index. No physical/native restore.

| Checkpoint stride | Archive bytes (excludes common 4.35MB source palette) | Max theoretical seek frames | Fixed tested indices decoded frames |
|---|---:|---:|---|
|1|4,011,167|1|1,1,1,1|
|4|1,359,469|4|1,1,1,1|
|8|719,012|8|1,5,1,5|
|13|399,421|13|1,5,9,13|

13 dense W separate logical 1,348,495,824 bytes vs incremental archive399,421 + source palette4,350,115 bytes; not equivalent to entire physical checkpoints or teacher-history ledger. Fixed seek indices biased to stride4 checkpoint hits, **do not claim typical random latency from this subset**. HDC217 all-index balanced seek and rotating timing order prereg. Raw per-frame archive/timing in result JSON.
