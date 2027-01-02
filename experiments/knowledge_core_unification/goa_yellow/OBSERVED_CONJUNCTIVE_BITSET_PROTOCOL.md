# Finite-domain bitset followup (frozen prior hash/Leapfrog panel)

Goal: test whether exact caller-declared ≤128 named member integer masks
improve conditional observed conjunctive enumeration. No persistent index,
new fact, geometry or inference. Actual current slot extraction/projection,
independent complete enumeration and witness checking unchanged. Every
mask bit denotes one exact named member in the independently verified
finite query domain after ordinary exact arc semijoin. Charge indexing,
sorting, bit initialization, mask OR/intersect, popcount and bit iteration
conservatively by Python bigint digit width (CPython bits_per_digit, not
assumed hardware cycles). Same pooled work and output budgets.

Methods fixed before fresh HELD panel: original dynamic bound hash,
strong exact-MRV hash, bitset bound + bitset exact-MRV (identical objective
controls); prior sorted Leapfrog frozen negative and optional transfer
control. Ordinary hash exact-MRV is additional strong baseline, not a
weak materializing join. For CPU, descriptive median process monotonic
wall time with same actual Map/query, randomized method order, repeated
full cap calls; separate from deterministic logical work and not native
resource use.

Fresh seed families: dense/close-selective triangle, hub/skew triangle,
sparse/functional triangle, sparse-role-filter triangle, square and
skew square; variable sizes 12,24,32,64,96,128 where output caps allow,
square smaller (up to24), strict singleton and source/conflict controls.
Independent raw current HKB finite assignment oracle, complete provenance,
same unknown/conflict and bounded output rules. Include dense large
cases expected to stress mask intersections and sparse small controls
where index overhead may dominate. No held-based method selection.
Separate original U16 typed named-domain transfer only if feasible.
Report negative if bitset cannot beat strongest hash or only CPU wins.
