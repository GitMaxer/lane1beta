# GOA-YELLOW · opportunistic root-bound certificates, locked protocol

Predeclared 2027-01-02 04:09 UTC before implementation. Earlier frozen
operator, hybrid and component artifacts remain unchanged.

## Hypothesis

The strongest prior static core+color solver already computes a root core
and greedy coloring, so retaining proof data may provide an independently
checkable global upper bound with less work than separate component/color
traversals. If an initial greedy incumbent has cardinality L, any vertex
with degree < L in the current root candidate graph cannot belong to a
clique larger than L. Record completed elimination rounds; independent
verifier checks each removed vertex against the pre-round candidate set.
A valid coloring of the surviving graph bounds any improvement.
If root core is partial, cardinality of the surviving set is a safe upper.
The global cap is max(L, min(surviving-size, color-count, verified-functional-cap)).
A witness reaching this independent bound is an independent local optimum.

Retain only already-computed root coloring order/classes, not new coloring.
Charge certificate capture/copy and root elimination-round capture inside
the same entire search work budget. Capture incomplete data only when
mathematically valid (completed elimination rounds); incomplete coloring
must not be treated as complete. Exact traversal completion without an
independent bound is distinct from a certificate.

Optional functional-group bound is lazy: only inspect proposals if
root coloring/core has not already proven optimum. Inspect bounded,
disjoint proposed buckets intersecting current root survivor set; do not
validate cross-bucket forbidden pairs unless the proposed aggregate cap
would strictly lower the currently independently proven upper. Verify
only cross-value pairs among surviving vertices, all explicit hard
forbidden, before committing any group cap. Unknown edges cannot authorize
group constraints; duplicate same-object observations count up to max
bucket size, not one. Charge all inspection/validation and capture.
Stop if an independent cap is reached; otherwise continue same exact
branch search. No metadata or HKB truth inference.

## Controls and independent validation

Compare prior exact hybrid always-color static, instrumented root
certificate-only, and root certificate plus lazy functional proposals
under identical full deterministic work caps. Graph setup and independent
output verification separately timed (not exact hardware instructions,
HKB access cost or physical ATP). At most a verified root upper proof,
not semantic inference. Test all simple graphs 0–5, random small
three-state graphs with cutoff budgets, forged elimination rounds,
tampered colors, conflicting/unknown proposals, disjoint/overlap/duplicate
value groups, and actual pinned HKB fixture if available.

## Fresh benchmark, no post-hoc policy selection

Seeds 3101,3103,3107,3111,3113; n=24,48,96,192; charged budgets
8,000 and40,000; nine fixed families:
1. sparse Bernoulli .06 + chain,
2. dense Bernoulli .70 + chain,
3. disjoint equal cliques (six groups; known n/6),
4. complete multipartite parts of 3 (known n/3),
5. near-multipartite (.12 crossed missing, .03 within added),
6. planted clique n//5 with .12 background,
7. functional slots six groups ×3 value buckets (cross-value forbidden,
   duplicates compatible, cross-slot compatible p=.35),
8. functional disconnected slots (known max bucket size),
9. functional multipartite stress: six independent functional slots with
   bucket size ~n/18; each different-slot pair compatible, same-slot
   different-object pairs forbidden, duplicate same-value pairs compatible.
   Known maximum=sum largest object-bucket multiplicities over slots.
Nonfunctional absent pairs independently hard forbidden with p=.15.
Permute all IDs/order. Compare all cases including cutoffs, no outcome
based exclusions or threshold tuning. The maximal certificate-only
operator is not promoted if completion/witness regresses: report
independent proof coverage as a separate outcome, not a speedup.
Lazy group route passes only if aggregate independent proof coverage
improves vs certificate-only with no loss in completion/witness sum,
or strict more exact completions without lower aggregate size.
Record preprocessing/capture/inspection/validation work and paired
certification-first quality. No new HKB/native execution claims.
