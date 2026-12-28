# V41 — causal dual physical/event-clock trace bank

02:00–02:02 UTC (2026-12-28). New research-only
`DualClockBank`, motivated by the distinction between physical time
and event-triggered computation in [covariant spatio-temporal receptive
fields](https://www.nature.com/articles/s41467-025-63493-0) and
[dual memory pathways](https://www.nature.com/articles/s42256-026-01255-3).
These papers motivate the question; this candidate is not their
architecture or result. Native Laplace: L_i(t+1)=a_i L_i(t)+x(t).
Event-only: on x=0, L_i(t+1)=L_i(t); otherwise native recurrence.
Mixed: physical indices 0,2,4,6; event indices 1,3,5,7. Same dynamic
8×32 FP32 state (1024 bytes), plus parameters; no new native
scheduler or shortcut, no skipped physical ticks. Event-only
invariance follows from inserting identity updates; it necessarily
discards silent inter-event durations, so is not a substitute for
native physical memory.

Independent reserve (200+160+120 prior train/test inventories
excluded), 160 official train, 80 test rows, same two unseen speaker
IDs; exact SHA-pinned V39 archives. Source 120 bins padded to 144:
original +24 silence, +24 onset silence then original (no wrap),
interior 12 silence after bin60 and 12 terminal silence. Same exact
nonempty input sequence and total mass for all three. Every
per-sample native owner restored, each physical EC tick and
native Laplace recurrence verified. Event-only 240/240 samples,
both transformed states bit-exact (480 comparisons). Bag same.
Train-only speaker fold selection: clean or clean+onset augmentation,
interior gaps never used in fit. Detached linear classifier, count/80:
| bank | clean fit base/onset/gap | onset-aug base/onset/gap |
|---|---:|---:|
| native physical |33/17/35|28/33/31|
| event only |33/33/33|33/33/33|
| dual clock |33/28/34|31/34/31|
| bag |28/28/28|28/28/28|

Onset-only exact invariance without losing clean score for
event-only; dual partially robust but not consistently better.
Event-clock removes silence semantics by construction, native
augmentation recovers shift at cost to base. No evidence that this
qualifies a live new clock or language mechanism. Native event
presentation counts: 103,680 actual local ticks, 1,916,274
unique events, 5,748,822 presentations. Two focused tests passed.
Public, detached, non-standard subset, no GPU/energy claim.
