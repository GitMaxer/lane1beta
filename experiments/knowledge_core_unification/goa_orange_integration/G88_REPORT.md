# G88 — exact top-k from physically packed phase prefix tiers
Three actual packed 4-bit-per-plane prefix arrays; query full
observed phase, conservative outward candidate intervals, prune
only upper strictly below kth lower, refine survivors then exact
source callback (scores and stable top-k not approximated).
Exact surviving source code checked against all archive tiers;
caller supplies frozen archive contract, not freshness authority
for unseen pruned source. Refuse insufficient exact-read cap.
Equal retained packed archive 1.5 bytes/plane vs exact float64
8 bytes/plane (archive separately retained, full source still
needed for exact fallback). Actual packed selected bytes plus
validation bytes and exact source row bytes counted.

Actual 480 MHEALTH descriptors, 48 held queries per dimension,
96 candidates from two disjoint held actors, query from third;
64/256/512 experimental real dim, 3 modes×3 tier caps =1296
exact top-5 screenings and scores, all exact. Full exact vector
kernel oracle, not semantic target. At 3 tiers:

| Real dim | Phase exact rows of96 / total traffic vs full | Box | Circle-box | Phase CPU vs full |
|---:|---:|---:|---:|---:|
|64|5.15 /14.9%|10.62 /26.7%|6.90 /18.2%|6.02× slower|
|256|5.15 /14.9%|9.85 /25.5%|6.73 /17.9%|3.56× slower|
|512|5.08 /14.8%|10.08 /25.9%|6.67 /17.9%|4.40× slower|

At 2 tiers phase ~6.5 exact rows and ~16.3% traffic; little
incremental traffic gain third tier. 4-bit first phase tier alone
~30 rows, ~43–44% traffic. All source/validation overhead charged.
Promising when exact source transfer is expensive; full dense local
CPU remains faster at this size, no default and no HKB/native/
energy/semantic claim. Code archive source contract not authority.
