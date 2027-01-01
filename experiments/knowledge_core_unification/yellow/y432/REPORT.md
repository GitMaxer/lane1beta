# Y432 — Exact source-qualified support-cover selector and logical microzone revision

**Status:** detached combinatorial candidate generation for Y425/Y428; no live routes, no factual write, no new physical edges, no native or HKB learning claim. This complements Y430 feedback, rather than replacing it: it does not train a feedback controller or consume labels/target values.

## Exact support-cover problem

The currently recovered actual HKB `QualifiedPacket` is validated against the Y428 process-local `JoinPin` (actual owner identity, generation, epoch, source, address, payload, immutable `h`, physical map and topology). The received support mask is the union of observed HKB facets, not an externally supplied answer label. Calibration observations independently revalidate actual HKB packets; source lineage event IDs, full source pins and explicit groups may never overlap the current source or each other. Cross-context/duplicate/revoked observations fail closed. No fixation on response label or target vector is used.

Let `S` be the complete observed support mask, `Z_i` exclusive logical eight-facet partitions, `c_i>0` costs. Every cover must contain each zone `i` for which `Z_i ∩ S ≠ ∅`: disjointness means no other zone can recover a facet in that zone. Choosing those mandatory zones only therefore attains the exact minimum possible cost, `C_min = Σ_i c_i 1[Z_i ∩ S ≠ ∅]`. Every extra zone or optional edge has positive integer cost. Chemistry ceiling `q∈{0,256,512}` uses Y425 `Chemistry.ceiling`; effective budget is `min(requested, floor(c_full q/512))`. A smaller explicit required mask cannot silently reduce factual support.

For feasible candidates `P`:

`U(P) = Σ_{i∈P} Σ_{s∈CAL} |Z_i ∩ s| + Σ_{(i,j)∈E(P)} Σ_{s∈CAL} 1[Z_i∩s≠∅ ∧ Z_j∩s≠∅] - λ C(P)`.

This integer empirical support/coactivation objective is a **coverage proxy**, not a calibrated probability of correct language, measured physiology, or useful knowledge. All 255 nonempty logical zone sets and every feasible subset of explicitly permitted graph edges are enumerated, including extra capacity that may be useful for other observations. Edge family is bounded to at most 12 and must be a subset of the declared topology, default none; edges are logical endpoint coactivation only, not physical connectivity. There is no implicit graph augmentation. Top output is capped to 64 to fit Y425; exact feasible count and omitted count are reported, best/second objective includes every enumerated candidate. An objective tie or fewer than two feasible routes gives no unique winner. The planner still needs Y425 actual evidence and Y428 complete positive support after weighting; a cover is not a native read authorization.

## Logical split and merge

The generation-preserving physical map consists of 64×4 cells; each of eight logical zones has exactly eight facets and occupies one physical column. This stage evaluates a bounded logical split/merge: two same-column zones split into 7+1 parts and cross-merge the singletons. Physical cells never move; their assigned logical membership changes. All 768 valid same-column singleton swaps are evaluated by minimum cover cost on FIT-only masks. Exact FIT ties refuse (no CAL tie-break). One unique improved FIT proposal is admitted only if independent CAL aggregate minimum-cover cost also strictly improves, with no individual CAL cost regression by default. FIT/CAL source and group receipts are disjoint. No HELD data tunes the map. Accepted proposal changes structural digest, invalidating every old Y428 JoinPin; graph, calibration and feedback context must be requalified for the new logical geometry. No automatic application or native change.

## Evidence

`PYTHONPATH=/path/to/lane1beta-yellow OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/yellow-native-env/bin/python -m unittest -v` in this directory: 6/6 PASS, 3.283s.

- Actual HKB deterministic bound-world owner seed 37501, binding seed 27501; current held packet supports facets 27/35/50/62. Eight source-disjoint current HKB packets CAL. Independent brute-force oracle across **51 budget×chemistry combinations** (0..16 integer budget and 3 chemistry states) reproduces exact feasible count, candidate ordering, objective, costs, support counts and tie decision. Minimum cover cost = 5. Full budget permits 128 candidates, 64 explicit omissions at default output limit, objective tied (no winner). Two-candidate output limit preserves exact winner/tie; default with no admitted edges produces no logical edge proposals. `h` signed-zero bytes and HKB packet remain unchanged.
- Query leakage, repeated source/group, absent requested support, non-admitted edge, old map/generation, revoked CAL packet refused. Zero cost penalty produces true ambiguity refusal.
- On actual synthetic HKB facts produced with explicit support masks (not native dynamics), four FIT and four independent CAL sources: unique swap facet 0 ↔ 8, logical zones 0 and 1, all physical cells preserved. Minimum cost for each cohort: **8→4** total over four sources; not one CAL row worsened. Old map pin refused. This demonstrates feasibility of exact logical revision, not generalization in a real organism.
- Separately constructed CAL regression fixture rejects the same FIT-inspired swap; the original bound-world cohort yields a FIT tie and no proposal. These negative results prohibit arbitrary geometry adaptation.

## Next

Combine candidate family with source-qualified adaptive `g` evidence and actual physical chemistry at request time. Verify current source and map hash before every tick. Candidate coverage says that required facets can be represented, not that they remain separable after native nonlinear dynamics; direct post-CA3 structured delivery, physical spike observations, and matched sham/full-vocabulary natural EOS qualification are separately necessary. Do not equate observed HKB support co-occurrence with physical edge evidence.
