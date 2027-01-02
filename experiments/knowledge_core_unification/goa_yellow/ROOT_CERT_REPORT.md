# GOA-YELLOW · opportunistic root certificates, lazy group bound

## Mechanism

Instead of a second component partition and full root recolor, retain the
already-computed root core/color proof from strongest static core+color
search. Initially let L be the greedy feasible incumbent. At every root
elimination round, each removed vertex must have induced degree < L in
the pre-round surviving set. Therefore no clique larger than L can contain
it. A verified coloring of the surviving graph bounds any improvement.
If capture is interrupted, only completed contiguous removal rounds
remain authoritative; an incomplete coloring is not a coloring certificate.
Independent upper is max(L, min(surviving count, retained color count,
verified functional cap)). Exact exhaustive traversal and independent
proof-reaching are separate.

Only inspect lazy functional proposals if the root proof has not already
reached the witness. Distinct value buckets must be disjoint; intersect
with root survivors. Compute hypothetically best cap and inspect explicit
hard-forbidden cross-value pairs **only if** it strictly tightens the
already verified upper. No group cap committed on budget cutoff,
unknown/conflict mismatch, or overlapping membership. Duplicate same-value
facts count by bucket multiplicity, not one. Unneeded proposals are ignored
and receive no authority. All capture, inspection and validation work
charged in the full deterministic search meter. No HKB write, native or
semantic claim.

## Qualification

Pinned protocol SHA256
`2fa7add56f06f40e25ebe06a35513d7d3d6a068b3fd4b11aeec2adb30123e7b2`.
6/6 test groups passed; combined operator suite 24/24.
Independent set oracle covers all 1,100 simple graphs n=0..5 and 32
random three-state 6/8/10/12-node graphs ×7 work budgets with deterministic
re-execution. Adversarial forged degree rounds, false colors and group
receipts rejected. A separate deterministic mechanism test deliberately
exercises a real useful lazy group bound (not a benchmark-selected
success claim), rejects removing an actual forbidden pair to unknown
and rejects overlapping proposals; budget boundary sweep verifies no
unqualified group commit. If already certified, unused invalid proposal
is ignored without validation because it grants no authority.

Actual pinned typed HKB implementation (root reference SHA256
`68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`),
six authored observations, one functional slot with duplicate same-value
and conflicting alternative; actual FactGraph work21, group adapter work30.
Independent exhaustive answer max2. Root proof independently certifies
2 from degree peeling (no separate coloring or group inspection).
Original HKB version preserved; this is typed-map execution, not SNN/native
readout or a production dataset.

## Fresh equal-budget panel

180 graph instances ×2 budgets ×3 methods = **1,080** rows,
2,160 solver calls including deterministic repeats, all independently
verified. Known exact truth 480 rows, 411 complete, 274 explicitly
independent optima, no wrong known maxima. Deterministic disjoint,
multipartite and grouped structures are repeated ordering robustness,
not topology independence; stochastic families use fresh seeds.

| Method | Complete/360 | Witness sum | Whole charged work | Independently certified optima |
|---|---:|---:|---:|---:|
| Prior exact static core+color | 247 | **5,339** | **3,290,300** | 0 emitted |
| Root certificate | 247 | 5,331 | 3,309,076 | **165** |
| Root certificate + lazy groups | 247 | 5,330 | 3,350,248 | **165** |

Root certificate upper strictly tighter than prior static explicit
size-only upper on **345/360** cases, worse0; 165/360 optima can be checked
without replay. This is a genuine proof-coverage improvement, not a
claim that the previous static's 247 complete results were wrong.
Capture47,729 charged units; net whole meter +0.57%, after savings from
independent bound reaching. 0 wins,354 ties,6 losses by certification
then witness size; aggregate witness −8. Thus **not a universal faster
default replacement**. It is an opt-in formal-proof mode with clear
overhead and an explicit alternative to standalone component certificate
generation. Median observed solver-time .11774 vs .12701 ms is an
observational measurement only, not a throughput or native speedup.

Lazy grouping **fails** the separate prespecified gate: 92 inspections,
0 material tightenings, 0 validation runs, 0 added independent optima.
Inspection87,918 charged units; net +1.24% whole work vs certificate-only,
one smaller incumbent, 359 ties. The targeted mechanism test establishes
that the positive branch is functional, but the independent panel
establishes no benefit. In these fixtures root coloring/core already
matched or beat the prospective functional cap. Retain lazy groups
default-off; no threshold retuning on this panel. Skipped validation is
correct behavior, but even bounded metadata inspection is nonzero cost.

Family breakdown of independent optima (certificate-only): disjoint40/40,
multipartite35/40, functional-disconnected36/40,
functional-multipartite26/40, planted28/40; sparse/dense/near-multipartite/
functional random0/40. All completion counts match prior static in each
family. No claiming independent certificates when root color upper remains
loose even after exhaustive exact traversal.

## Integration decision

Use prior static for ordinary maximum-clique requests when feasible
incumbent/compute are the objective. Offer the root-certificate operator
explicitly only if independently inspectable optimum proof matters or
certificate is part of requested reasoning receipt. The upper proof
refers solely to the finite current compatibility graph; it is not an
HKB completeness or factual truth certificate. Future work could choose
proof-on-demand based on GOA decision utility and report proof coverage
separately. No automatic lazy-group activation and no external geometry,
Mesh, or physiology modifications.

Artifacts: `root_certificate.py`, `test_root_certificate.py`,
`benchmark_root_certificate.py`, `ROOT_CERT_PROTOCOL.md`,
`ROOT_CERT_BENCHMARK.json`. All previous phase files frozen.
