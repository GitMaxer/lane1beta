# V42 — exact full-score DHT shadow with packed symbolic block matching

Started ~02:02, tested ~02:03 UTC. [Norouzi et al., Multi-index
hashing](https://arxiv.org/abs/1307.2982) motivates separating
exact address scoring from approximate search;
[IBM in-memory HDC](https://research.ibm.com/publications/in-memory-hyperdimensional-computing)
motivates packed symbolic matching. This implementation is *not*
MIH or PIM. Existing 16×6-bit native address packed into a 96-bit
integer; XOR then OR-reduce within fields and count nonzero fields.
DG shard uses actual native active-set Jaccard, not ordinary
Hamming or shared inactivity. Full score uses native per-shard
0.25 threshold, native salience, native order/tie rule. Native
LSH differs because it scores only found shard records. This is a
new exact complete-current-receipt comparison, no purported
replacement or native live permission.

Actual two native owners, 256 and 1024 DHT residents recorded
through native step/store, 1282 local steps incl subsequent
native writes. Native replay buffer capacity is separate from
DHT residency. 192 same-query pair checks over exact and
perturbed actual stored modalities, zero packed/scalar oracle
mismatch in IDs, scores, shard hits; two subsequent native writes
invalidate the snapshot. Corrupt/missing receipt fails closed.
Native exact cues and controlled random perturbations of stored
modalities (no whole organism language, not natural noise).
Correct target top1/top5:
| N | cue noise | native LSH | packed full |
|---:|---:|---:|---:|
|256|0|32/32|32/32|
|256|.10|4/6|19/21|
|256|.35|0/0|1/1|
|1024|0|32/32|32/32|
|1024|.10|0/4|11/17|
|1024|.35|0/0|0/0|

Each denominator32; full exact native scoring still fails on high
noise. LSH inspects ~500 or ~1900 records vs full 1024/4096.
Snapshot packed scoring ~0.35/1.35 ms vs native approximate
~0.14/0.41 ms, slower; scalar checked oracle ~5/20 ms includes
current receipt scan. Packed logical payload 66 bytes/episode
(4×12 codes, DG mask2, ID8, salience8), Python overhead excluded.
Current validation and compile times separate; no O(1) freshness
claim. Three focused tests, including all 4096 6-bit field pairs.
Next V43 optimize vectorized complete scoring and audit whether
strict freshness amortization leaves a practical CPU advantage.
