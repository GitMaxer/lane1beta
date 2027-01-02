# N30 — independent G63 exact batched pair proposal and actual work-cap review

Exact source `857dd3455ef04d331cc6dbb6108fcb7ddb834aed`, 13 verified SHA256 files (N30_SOURCE_PINS.json). Detached numeric and stock HKB component checks only. No native ticks, graph, training, central edits or source association.

## Exact numerical and first-proof parity

Scalar pair proposal maximizes the concave piecewise-linear lower bound over λ=(t,1−t); extrema occur at endpoints and finite vertex-line crossing breakpoints. Batched proposal preserves exact order: endpoints first, each vertex pair then facet order; invalid slots masked and never considered. Each candidate t still independently verified by the original normalized nonnegative certificate against actual simplex extrema, in original **pair** order. Proposal batch is not evidence itself.

- 200 exact vector/scalar proposal outputs (1/3/9/24/64 missing facets, 1/7/32 pairs, scales1e−12…1e6), including coincident lines, zero denominators, identical objective ties and nextafter near-equal lines. Exact array equality, ties choose first endpoint.
- 72 independent random products D=1/2/4, actual full and partial masks, coefficient scales1e−3…1e4, tiny constraints and mixed positives/negatives. 4 per-region pair caps0/1/7/28 = 288 complete scalar-vs-batched decision comparisons: same first proof/status/weights/lower bound/logical checks, including independent/stock-complete cases; all definite results agree with actual complete state and independent vertex certificate check. N29 tolerance0 cancellation case stays safe. Forged proposal t NaN/Inf/negative/>1 or arbitrary valid t on a known feasible region never emitted outside.
- Monkeypatch instrumentation counts actual `_pair_proposals` row chunk lengths / `_pair_proposal` invocations and independent `_certificate` checks. Returned `pair_evals` and `pair_checks` exactly measured; first successful check can be 1 with 6 speculative proposals, all six charged. Empty cap0 and independently conclusive/fully observed region evaluate 0 proposals/checks/scratch.

## Scratch and aggregate actual-work boundary

Named-array proxy per pair is 1,720 B at one missing facet, 1,105,984 B at64. Exact capacity per−1 falls back to scalar; per permits one batched pair, 2per two, clipped at max32 chunk pairs and remaining per-region cap. Measured batched chunk sizes obey proxy and `pair_scratch_bytes` exactly equals peak chunk proxy. `max_pair_scratch=0` permits bounded scalar fallback (not zero memory), and reports **zero batched proxy**, not actual scalar temporary/RSS use. The scalar incumbent allocates bounded scratch arrays; this option is a batched-memory budget, not strict total working-memory limit, as protocol says fallback. User-visible performance claims must distinguish it. No latency/CPU/RSS measurement in this independent review.

## Actual HKB source adapter with speculative tails

Independent fixture of seven exact current source frames: four anchors and **two distinct** candidate identities whose first facet is unknown (same numeric geometry), plus one fully observed candidate. Stock read instrument captures actual owner and returned Frame. All seven role proof joins exact frame SHA/five pins/typed direction/canonical scope, recipe and source work. At generous cap, scalar checks/evals2/2 vs batched2/12 (first successful pair in each six-pair batch): both partial candidates and full candidate definitely out, exact normalized region outputs and source receipts.

At **aggregate actual cap2**, scalar checks both partial candidates and certifies both; batched evaluates two proposals for the first candidate, checks one, and must leave second partial candidate unresolved (fully observed candidate still stock outside). This is intentional and **safe** resource tradeoff: same individual proof method at same budget, but speculative batch tail consumes aggregate work, so later candidate availability can be lower. Source reads still7/7, all source receipts identical, scope_complete remains explicit current read scope. `max_pair_scratch=0` scalar fallback restores both within cap2; cap0 leaves both partial unknown, zero evals. Counters reflect numerical proposal work, not merely checked certificates.

G62 canonical raw alias across positive/exclusion groups still exact full result (4 distinct anchor proof rows), same-value anchor source revision updates only affected frame/pins while recipe/geometry/candidate rows unchanged, extra unknown unrequested RegionSpec packet has no read and no geometry effect, invalid scratch cap refuses before source I/O. N29 wrong scope/role/time/expected identity, foreign namespace, source revokes, byte/union caps and equal cold clone diagnostic re-read also remain green on exact G63 source. The adapter is caller-serialized current explicit HKB read, not durable source authority; `scope_complete` does not mean every declared RegionSpec packet, all HKB or known facets. No remaining ordinary API/source-integrity false admission found on these controls. All execution flags False.

## Tests

N30 focused 5/5, N29+N30 combined **14/14** at exact857dd345. Reproduce `pytest -q .../test_batched_pair_review.py .../test_partial_constraint_review.py .../test_observed_constraint_review.py`. No new semantic/physical claim.
