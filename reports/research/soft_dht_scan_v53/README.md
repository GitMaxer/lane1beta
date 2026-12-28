# V53 — quantizer-aware soft native DHT scoring

02:18–02:19 UTC. [IBM sparse block code factorizers](https://research.ibm.com/publications/factorizers-for-distributed-sparse-block-codes)
and [HDC robustness to memory errors](https://research.ibm.com/publications/assessing-robustness-of-hyperdimensional-computing-against-errors-in-associative-memory-invited-paper)
motivate a tolerant shadow metric, not reproduction of factorizer.
Native quantizer inserts block-specific modular offset 3i. Undo
offset BEFORE comparing actual scalar quantization indices
u=(code_i-3i) mod64. Triangular kernel max(0,1-|u-v|/r)
per dense EC/CA3/context block, r=1 exact equality,
r=2/4 tolerance. No circular distance (0 and63 are distant
saturated scalar values). DG active-set Jaccard and native
salience/threshold/shard order unchanged. Same immutable existing
byte addresses, no new learned state; full scoring alternative
not native LSH parity. 256/1024 actual native DHT residents,
64 fresh unstored actual localized EC observations, **1344**
actual local native ticks; 256 query receipts, radius1 exactly
matches strict full-score comparator on every one.

Top1 / top5 target counts, n32 each:
| N | cue noise | native LSH | strict full | soft2 | soft4 |
|---:|---:|---:|---:|---:|---:|
|256|.10|1/2|17/21|30/31|32/32|
|1024|.10|1/2|14/19|31/32|32/32|
|256|.35|1/1|1/1|6/7|16/22|
|1024|.35|1/2|1/2|1/4|10/14|

All exact cue arms32/32. Controlled synthetic perturbation of
actual stored modality tensors, not source dataset benchmark.
Moderate soft4 64/64 vs strict31/64 top1, high26/64 vs2/64.
BUT fixed .025 margin yields false accept on new never-stored
native physical cues: n32 per size, native LSH6/0,
strict7/2, soft2 12/3, soft4 13/5. Larger tolerance increases
false recognition; cannot promote. Two focused tests including
noncircular extreme quantizer and radius1 parity. Next V54
fit separate selective guard from V53, test new native owners
and previously untested .20 perturbation, no production.
