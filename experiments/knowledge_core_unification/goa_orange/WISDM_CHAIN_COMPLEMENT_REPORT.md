# CSA18 — real multi-hop partial transport complement: exact refusal

## Explicit affine geometry

Observed WISDM source views: phone raw-axis moments → phone invariant
physical descriptors → watch invariant descriptors, and reversed
devices. Each hop FIT actors independent (10+10), per-hop CAL5+5,
separate chain CAL5, HELD16; known12/held6 activity contexts.
Repeated raw/invariant/device windows of the same participant/activity
are not independent votes; coarse device pairing is not synchronous
measurements or causal truth. Fixed actual source descriptor SHA
and public archive as CSA05.

Hop1 known target rows R1 in its normalized intermediate coordinates;
hop2 source scaling D = diag(hop1 target scale / hop2 source scale).
For output coefficient restriction V2, unknown intermediate residual
δ orthogonal to R1 influences downstream coordinates through

`L = (I - R1.T R1) D P2 V2`.

Only machine-null combinations of L can be exact downstream overlap,
not arbitrary projected means. Include explicit affine origin/offset
when transporting represented coordinates. Conservative machine
tolerance, ambiguity band treated nonzero, canonical retained basis,
verify residual. Stable variants restrict each hop to CSA16
FIT-certified rowspace, then apply identical exact nullspace test.
**No approximate noise/radius assumption or arbitrary near-null rank.**
Full target/intermediate origin fill is an explicitly invalid-for-exact-
composition numeric diagnostic, not a measured fact.

## Source prediction separation

Preprocessing creates physically separate public FIT/CAL/held-source
and held intermediate/target audit NPZ shards from pinned exact
descriptor document. Benchmark process loads/checks public shard
only, then fits and commits all rank2/4 source-only predictions (IDs,
map digests, tensor keys/shapes/bytes) before even hash-reading or
opening corresponding audit shard. Audit joins exact held source
identities; no audit values passed to fit, qualification or source
prediction. Separate SHA pins and commitments in artifact. Same
total FIT/CAL observation row counts confirmed for pooled direct
controls vs both hops/chain CAL. No HKB calls or source authority.

## Result: exact intersection absent

48 geometry cases = six splits × two device directions × two ranks
(2,4) × base/stable. **48/48 exact downstream rank zero.**
Base ranks (2,2) and (4,4); stable restrictions sometimes reduce
one/both ranks, never create a leakage-null combination.
Smallest nonzero leakage singular value .021224; max machine
tolerance 8.807e-12; minimum singular/tolerance ratio4.70e10.
Thus this is not numerical ambiguity. Both individual hops pass
their separate CAL on127/432 base and112/432 stable activity panels,
but exact composition still refuses every query. 6,808 repeated
HELD source rows per chain arm across rank/split/context/direction;
no output served. No escalation to high rank or approximate
direction to force a positive outcome.

After commitment, actual intermediate audit decomposes downstream
numeric error into known first-hop projection prediction delta and
unknown first-hop complement leakage. Maximum residual3.42e-14.
Examples of mean RMS in hop2 normalized overlap:
- phone→watch rank2 known: unknown .413 vs known delta .330;
  stable .415/.333.
- watch→phone rank2 known: unknown1.046 vs known .540;
  stable1.243/.647.
- watch→phone rank4 known: unknown .676 vs known .582;
  stable .798/.671.
The missing complement is material. Stability of individual maps
does not make the chain source-complete.

## Strong same-total-budget direct controls

Full direct pooled raw→target ridge trained on20 FIT actors,15 CAL
actors, same total observed rows (not fewer than chain); same held
actors/activities. Direct rank/mean also included. Chain numeric
maps+normalization bytes1,728 (rank2),2,496 (rank4); direct full
1,632, direct rank672–1,248, mean480, all within chain budget.
Stable geometry requires extra calculations; no exact output.

|scope|direct full correct/served|direct mean correct/served|base rank2 naive fill RMS|direct full RMS|
|---|---:|---:|---:|---:|
|phone→watch known|780/785|859/865|.813|.807|
|phone→watch held activity|361/364|361/364|.902|.910|
|watch→phone known|740/755|770/785|.761|.722|
|watch→phone held activity|376/381|330/333|.883|.868|

Full direct/mean qualified numeric candidates by same1.5 standardized
RMS CAL gate; none are source facts. Rank control projected CAL/HELD
rather than full fill. The seemingly plausible chain fill diagnostic
cannot license any exact target coordinate. Strict refusal is correct.
Measured setup: median two whole influence-fit builds58.2ms (includes
leave-group/stability; base diagnostic shares these builds), direct
full setup+fit31.0ms; source-only batch prediction diagnostic median
.089ms chain vs .055ms direct full. Not native latency/power.
No measurement of hypothetical additional intermediate directions
here; that is a separate explicitly observed-input task.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.prepare_chain_shards \
 --descriptors /path/atlas-descriptors.json --out /path/goa-chain-shards
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_wisdm_chain_complement \
 --shards /path/goa-chain-shards
```

All2,160 arm/context rows,48 leakage spectra, exact source/audit
shard pins, commitments, CAL row counts and timings in compressed
artifact. Four tests cover exact non-axis cancellation, affine scaling,
unknown audit decomposition, near-null refusal, stable restriction,
dependent FIT and held-audit exclusion. Benchmark only, never native
authority. Exact direction stopped because geometry provided none.
