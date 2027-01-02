# CSA22 — FIT one-SE group worst/regret/consensus sparse selection

## Predeclared policies, no new geometry or candidate training

CSA21 exhaustive mean FIT subset selection often underperformed simple
prefix/correlation strict CAL despite better diagnostic mean error.
Retain existing whole-FIT-group per-participant validation loss tuple
as additional metadata (same actor-excluded scaling/rank/λ arithmetic).
Original selection and numerical map identity unchanged.
Only candidate subsets of identical number of blocks, observed scalar
coordinates and requested target rank are compared. Let best be old
minimum FIT mean loss. Eligible subsets have mean≤best mean+best
group SE (heuristic, not confidence interval). Predeclared three rules:

1. Minimize worst FIT group loss.
2. Minimize worst group regret relative to best candidate for that group.
3. Maximize average Jaccard consensus with decisions formed by removing
   one existing FIT score-group vote; tie minimize worst loss.
   This is *decision sensitivity* from already computed group scores,
   not an extra nested refit or additional independent truth witness.

Then exact final FIT map rebuild for chosen subset/λ. No CAL/HELD
selection or fallback, no extra candidate CV. Compare prefix/correlation/
variance/fixed random plus strong dense budget best and static maximum
rank affordable under same numeric bytes, same-rank dense higher bytes,
direct full and mean, same-basis mean for each new map.
Exact observed coordinate requirement, explicit unknown target complement
unchanged.

## Actual WISDM A/B

Same separate source/target audit shards and actor splits as CSA21,
12 FIT families, five block/rank configurations. All **10,800/10,800
previous CSA21 rows exact** (original committed prediction hashes and
selected/qualified numerical fields), despite added group-score metadata.
17,928 total arm/context records,180 stability decisions (60 per policy).

|rule|switches/60|mean FIT loss delta on switches|worst FIT loss delta|worst regret delta|consensus delta|
|---|---:|---:|---:|---:|---:|
|one-SE worst|44|+.0349|−.1360|+.0126|−.479|
|one-SE regret|30|+.0335|−.0264|−.0599|−.434|
|one-SE consensus|7|+.0030|−.1558|−.0658|+.145|

Median eligible alternatives9.5. Pure decision median ~.97–1.00ms,
exact final selected map build .59–.62ms; no new candidate training.
These source-group stability optimizations do improve their designed
FIT preference, but not necessarily independent CAL/HELD utility.

Aggregate correct/served across the five repeated configurations
(same participant/context rows reused; **not independent sample counts**):

|direction/context|old best|one-SE worst|one-SE regret|one-SE consensus|prefix|correlation|
|---|---:|---:|---:|---:|---:|---:|
|phone→watch known|1506/1746|1241/1433|1359/1573|1493/1760|1828/2039|1796/2038|
|phone→watch held activity|803/936|682/808|696/839|750/888|1014/1141|893/1017|
|watch→phone known|2236/2394|2226/2377|2290/2439|2236/2394|2342/2469|2254/2392|
|watch→phone held activity|768/869|751/838|820/917|768/869|741/821|865/982|

Watch held regret gets52 more correct than old, but correlation control
still865 and diagnostic full target RMS worsens .856→.867. Phone held
worst group's FIT loss improvement does NOT transfer (803→682 correct,
diag RMS .885→.904). Consensus changes only7/60, all watch aggregate
identical, phone held loses53 correct. Static equal-budget max dense
rank2 gives watch b2/r4 known380/409 vs sparse original535/566,
regret536/566, prefix467/487; held118/142 static rank2 vs sparse original205/222 and regret219/238.
Full dense same-rank and direct mean remain stronger in some scopes.
Every comparison's same-rank known-direction coverage, same-basis mean
and full diagnostic RMS in artifact; no post-hoc policy switching.

**No default promotion**: empirically robust FIT worst/consensus subset
selection did not reliably improve previously unseen actors/activities;
simple FIT-dependent prefix/correlation remain strong. Preserve the
old mean-minimum sparse choice and explicit independent CAL refusals.
Potential next question: actor-only FIT CV sees all known activities, so
validate blocked actor+activity intersections to target novel combination
transfer rather than optimize one-dimensional score stability.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_sparse_group_stability  --shards /path/goa-sparse-downstream \
 --prior experiments/knowledge_core_unification/goa_orange/sparse_downstream_results.json.xz
```

All policy decisions, exact group-loss tuples, source-prediction commitments
and HELD/CAL rows in compressed artifact. Four new tests cover designed
stability criterion, no extra fit selection, invalid group lineage,
one-SE eligibility, same map memory and unchanged original digest.
No HKB/native execution or new topology; source evidence unchanged.
