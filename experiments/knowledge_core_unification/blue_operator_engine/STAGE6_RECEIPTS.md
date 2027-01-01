# Stage 6 receipt reconstruction

Exact five large XZ streams split bytewise into ≤600 KiB shards. Reassemble
and verify individual and final SHA256 with existing utility:
```sh
python reconstruct_receipts.py transport_post_corrected_receipt_parts.json --out .
```
Original filenames match NATIVE_TRANSPORT_REPORT, NATIVE_PHASOR_POST_REPORT,
PHYSICAL_EVENT_REPORT. The initial density comparison stored in stage 5
is superseded by explicit float64 baseline here (raw old receipts unchanged).
Native event sidecar files are complete standalone XZ streams with index.
Count only 5400 new sensitivity ticks (preflight18 already counted),
2840 post-phase and 720+720 native sidecar ticks; offline audits no ticks.
