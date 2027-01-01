# Y436 — Exact source-free minimax temporal branch-slot assignment

**Status:** detached configured-x codec schedule only, no native write, no new physical edge, no added tick, no autonomous decoding, no biological efficacy claim. Uses the six native Y431 `BranchCodec` map pins (two columns × three owners) from actual archived native maps. Current factual packets are separately recovered from actual HKB. No answer label, source coordinates, or held response tunes the map.

## Derivation

Given a previously admitted physical branch electrode with positive native gain `g_zb`, one declared factual channel `a∈[0,1]` needs x input `a/g_zb` before a common dose scale. Every channel receives exactly one distinct `(column,tick,branch)` slot. The available Boolean opportunity tensor is explicit; insufficient slots, stale map, or missing assigned opportunities refuse. Immutable map hash binds support version, declared channel positions, native map pins and gains/electrodes, opportunities, assignment, method, and minimum active facets. The live caller must verify actual native tree pins/opportunities before delivery; this archive benchmark does not claim their continued availability.

For fixed selected count `n_zt` (number of slots in column z on tick t), the cheapest choices are the `n_zt` available branches with greatest positive gain. With `S_zt(n)=Σ_{b in top n} 1/g_zb`, solve

`min_{n_zt} max_t Σ_z S_zt(n_zt)` subject to `Σ_t n_zt=number of declared channels in z`, `0≤n_zt≤available_zt`.

The relaxed `[0,1]` raw per-tick x-load box bound is exact by setting every channel in that tick to one. For each count choice, largest gains minimize the bound and total raw load independently; enumerating every count composition therefore yields a global optimum. All comparisons use exact `Fraction` arithmetic on represented gains, with tie-break total raw bound then canonical count tuples. The method is bounded, refuses if exact search exceeds its limit, and does not silently approximate. For the 16 channels per column, 7 gains and 3 slots of Y431, there are 21 count compositions per column, 441 pairs.

**Important distinction:** after normalizing to common per-packet configured input dose `D`, the peak fraction for arbitrary sparse supports can still be 1 (one positive coordinate). Raw-envelope minimax is not automatically a minimax of normalized factual signals. Initial `minimax` round-robin assignment improves the raw bound but can worsen actual normalized peak. No claim of universal dose improvement from the raw objective alone.

### Facet-constrained minimax

For the explicit versioned Y431 declaration of 8 possible facets, at least 4 active factual facets, each simplex has three pole channels summing to one, and level in [0,1]. Preserve the three pole channels of a facet in the same tick on **three distinct branches**; never merge values. Its level has its own independent slot. Require fewer than 4 pole-bearing facets at every tick across both columns. This means some active facet has its entire positive simplex mass outside every tick, guaranteeing a normalized peak strictly less than 1. More generally, if there are at least m active facets, cap pole-bearing facets per tick at m−1. For a finite positive max gain `gmax` and per-tick raw-envelope U, ratio `peak≤U/(U+1/gmax)<1` (a conservative analytic bound). The normalized ratio is not globally optimized among all possible channel arrangements; the raw objective is optimized *subject to* the above grouping constraint. For each count pair, enumerate possible integer pole-triplet counts; the three actual owners attain the same globally optimal raw envelope as unconstrained minimax, so there is no raw-bound penalty here. A packet not meeting the explicit minimum active simplex support refuses, not re-fitted. No implicit support-sensitive schedule.

At read time, actual `QualifiedPacket.validate` and independent process-local live-owner `PacketPin` are checked before and after the operation. Same-generation cloned owner, stale/revoked source, field outside declared positions, tampered map, missing assigned opportunity, nonfinite or FP32-unrepresentable dose refuse. Positive slots cannot be silently lost by FP32 conversion. One common scale across all slots gives configured x-input L1=D. Immutable source-free slot map is unchanged across sources. Sham permutes x-input values inside each occupied column/tick across assigned electrodes, preserving physical opportunity and per-column/per-tick configured dose (within floating arithmetic), while the fixed inverse retrieves incorrect values. This is a more tightly dose-matched control than a time-roll. The inverse tested here is on **configured x-input only**, not on actual branch voltage or downstream spikes.

## Evidence

Actual HKB 36 current packets from three independent deterministic Y431 bound worlds, 12 per owner. All use exact recorded native branch map pins (owners 27601/27603/27607); the three opportunity windows are hypothetical full 3×2×7 opportunities, not a new native replay. Total configured x dose .9 in each arm. Independently enumerate all 90,720 support/vertex combinations (4 of 8 facets, each 3 simplex vertices × 2 level endpoints), per source-free map. Since denominator is positive, a linear fractional maximum over each fixed support polytope occurs at a vertex. The table shows finite FP64 evaluation of every vertex, not an exact-rational normalized maximum certificate. The strict analytic <1 proof above does not rely on float evaluation.

| Owner | Raw envelope row → exact facet-minimax | Actual worst normalized tick x row → unconstrained → facet | All-vertex worst ratio row → facet |
|---|---:|---:|---:|
| 27601 | 31.0653 → 19.0442 (−38.7%) | .61326 → .63466 → .56141 | 1 → .893636 |
| 27603 | 33.5939 → 19.4909 (−42.0%) | .60817 → .61446 → .56110 | 1 → .888276 |
| 27607 | 57.7885 → 19.9931 (−65.4%) | .78948 → .61606 → .61832 | 1 → .908331 |

All 108 factual source×schedule arms (row, relaxed minimax, facet) preserve exact support; FP64 configured inverse max error `2.22e−16`, FP32 quantized inverse max `1.202e−7`. All 108 matched-sham arms have distinct wrong inverse, min facet-sham RMSE .12948, and identical tick dose to within `2e−16` summation tolerance. No physical conductance/energy or language benefit inferred. Raw minimax does not uniformly improve actual normalized peak; facet-constrained schedule addresses that observed limitation without tuning held values. It improves worst actual peak vs row on all three pinned owners, but not every individual source and not an autonomous/native result.

4/4 unittest PASS: independent literal slot-subset oracle verifies exact objective for all 255 nonempty two-tick/two-branch opportunity masks (55 feasible, 200 refused), actual HKB packet/matched sham/revocation/same-generation clone checks, missing opportunity/map/support/zero gain/FP32 underflow negatives, explicit minimum active support and complete pole-triplet distinctness, and exact relaxed bound attainment in the constrained fixture. Arbitrarily sparse normalized peak equals whole dose as a negative control.

Run from this directory with repo root on PYTHONPATH and native environment:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --archive /path/to/previous/y431/actual.json --out actual.json
```

The archive may be Y431 compact `{owners: ...}` or the raw owner array. `actual.json` preserves per-source source pin, field hash, map SHA, tick masses, max error, and sham result. Native follow-up must pin actual owner/tree map and naturally observed opportunities, deliver schedule only after a physical opportunity receipt, refuse partial windows, match per-tick dose, measure branch voltage, spikes, chemistry and full-vocabulary natural EOS. No forced extra ticks or direct answer injection.
