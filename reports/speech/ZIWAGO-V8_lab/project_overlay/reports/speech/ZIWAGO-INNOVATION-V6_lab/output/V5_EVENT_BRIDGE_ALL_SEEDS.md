# V5 → V6 event-timing bridge

**Status: PASS_ALL_SEED_EVENT_RECONCILIATION; archival diagnostic only.** It joins all four V5 event traces to actual comparator/emission counters. Quality scoring is restricted to the three seeds with supported family-held-out readout; seed 20264003 remains event-only.

## Observed counts

| Seed | First-position prompts | Fresh events | Silent | OOF correct among supported fresh | First source k<8 |
|---:|---:|---:|---:|---:|---:|
| 20264000 | 12 | 10 | 2 | 5/10 | 0 |
| 20264001 | 12 | 12 | 0 | 5/12 | 1 |
| 20264002 | 12 | 12 | 0 | 4/12 | 0 |
| 20264003 | 12 | 7 | 5 | n/a (unsupported OOF) | 0 |

- Preparation was silent for **96/96 physical ticks**: no zonal spikes, winners, or sources.
- Across all seeds, first-position activity was **41/48 fresh** and **7/48 silent**; only one source appeared before k=8.
- For the three supported seeds, **34/34 active rows** reconcile first comparator crossing, emitted spike, zonal raster, and Mesh source at the same tick; no refractory/metabolic output blocks were recorded.
- Seed 20264003 is retained but has only 7/12 fresh events and no supported OOF quality score; do not treat it as zero accuracy or pool it with the other seeds.

## Reading for V6

These old traces suggest that any first-event delay is upstream of event emission in active windows, while silent windows have no comparator/output event. This does not localize the silent-cell cause because archived post-latch voltage is not a valid cellwise comparator input. The first-source timing also does not predict quality monotonically (see the supported-seed reconciliation). V6 must measure its pinned pre-latch sidecar and replay on the new registered seeds before P is admitted. No production forward or V6 model job was run.

Provenance: event stage `4e9abbb18a04dc574d2f1579fb83bc27f0c3490e917338e7df24252e48a7d6b9`; threshold audit `1c136c770d99ef35cb7dd574dc83f06eb469b4893c008ccba3aaddbef0a8fa35`; output `0eb972d27ed91c99158d6fc428d73a57e094b02d814a30ecd2fa2d3945391bb5`.
