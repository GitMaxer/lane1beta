# Original acquisition wave trajectory — absolute first-event identity
**Main finding:** prior final qualification hid a real acquisition followed by loss. Seed302 achieves byte-exact short answer plus learned EOS in all three histories at fixed wave2, then loses all three by wave4 despite genuine onset events. Seed304 learns all three long responses at wave2, then loses them by wave8 even while its correct first-token margin grows. Increasing training alone is not a robust remedy.

Both native 12-wave original acquisition runs exactly reproduce the earlier full base receipts, original native updates, all final teacher/free full-vocabulary hashes, and final W. Extra observer queries verify state and Python/NumPy/Torch RNG rollback individually. Source pin 4aa429014f4a06ddc96b5140081389e98d477b6b, full 50,257-token vocabulary. All comparisons are exposed 302/304, not independent GPU qualification.

|Wave|302 short /3|302 long /3|304 short /3|304 long /3|
|---|---:|---:|---:|---:|
|1|0|3|0|1|
|2|3|2|0|3|
|4|0|3|0|2|
|8|0|3|0|0|
|12|0|2|0|0|

At the empty-history first decision, absolute native garden (short) margin against actual strongest rival evolves: 302 −0.0128, +0.0157, −0.0787, −0.2004, −0.5978; 304 −0.1241, −0.1532, −0.2427, −0.6928, −0.9966. The actual rival is quiet. Long quiet margin 302 grows +0.0056→+1.1560, 304 +0.1392→+1.6657. All sixty free onset decisions and sixty teacher onset decisions physically eventful, equal actual first readout scores in each matched query. Thus onset timing is not the reason for the short loss. Onset failure and later continuation/EOS are separate; the long 304 response is still incomplete despite strong onset. All phase positions and actual full-vocab target/rival scores are in receipts, including off-prefix flag for free continuation. Do not treat free wrong-prefix rows as teacher-correct evidence.

Training-time same-read W effects: short own scored onset 302 correct pre 1/12, after native W7/12; 304 pre0/12, after2/12. Long 302 pre8/12→12/12, 3049/12→12/12. This measures actual current read before and after the writer, not closed-loop behavior. First short training rival before other known tokens dominate was token570 (302) or17146 (304), not a hardcoded competitor.

The source-specific pairwise difference D rises even while absolute short margin falls. 302 empty-history D at wave2 +0.0238→+0.5582 at wave12, B +0.0038→−0.8769. 304 D +0.0340→+0.6691, B −0.1702→−1.3312. Both correct signs need D/2>|B|; increasing D alone cannot solve the common offset. 

## Offline two-constraint feasibility (no native injection)
At each fixed completed wave, use actual empty-history teacher onset reads, solve min ||delta u|| for signed garden-minus-quiet margin ≥0.1 in the two sources. All 10 wave×seed pairs feasible on actual reads; read cosines 0.9166–0.9724, correction norms 0.1501–0.5480. Using the same correction on the two alternate exposed histories yields positive pairwise margins in 39/40 individual source-history cases (one 304 wave8 short margin ≈−0.0005). This refutes a claim that the two source reads are exactly aliased; it does not prove full-vocabulary feasibility, correct continuation, or learnability under live dynamics. No weights actually altered, no inference reranking. 

## Evidence and scope
3,236 simulation ticks (2,068 extra rollback probe ticks), 156 scored SLL updates; 168 actual training target positions and 120 additional physical probes (60 free, 60 teacher). 10 focused math/audit tests. Original final probes also rerun as part of base and exact. No main/PR63 or reserved 305–308 change. Source inspection reveals global token frequency scaling halves garden credit even at its unique onset, while quiet onset gets full credit. [Prospective allocation test](ALLOCATION_PLAN.md) is in progress; no candidate result here.
