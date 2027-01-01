# Stage 8 full receipt reconstruction
Context factorial raw original .xz streams are split into byte chunks:
```sh
python reconstruct_receipts.py context_receipt_parts.json --out .
```
Metric receipts are standalone .xz. Availability and burst localizer use
typed lossless dedup shards; follow respective reports and
native_receipt_shards.py CLI, manifests validate each part, packed stream,
logical canonical data SHA. Original raw and monolithic packed duplicates
not published. Summaries are independently compressed and can be
decompressed with xz -dk. Actual counts: context 19,808 + balanced metric
1008 new + phase availability 14,424 + comparator replay 288 =35,528
new verified physical ticks (no old CAL repeat).
