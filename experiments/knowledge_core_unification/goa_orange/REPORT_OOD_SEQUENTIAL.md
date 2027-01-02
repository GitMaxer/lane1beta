# CSA50 — Source-only support before optional second chart acquisition

**Negative default.** Operational source support is not the same as
conditional usefulness of an additional observation. A numerically nearby
A does not prove that B reduces forecast error, and a distant A may benefit
most from reading B. No factual uncertainty is discharged by this test.

## Protocol
Fresh six seeds each on pinned actual MHEALTH/PAMAP2 synchronized
accelerometer windows (same exact extraction and archive/source pins as
CSA49, UCI DOIs 10.24432/C5TW22 and 10.24432/C5NW2H). Independent actors
5 FIT/3 CAL/2 HELD and 4/2/2; whole omitted activities absent from both FIT
and CAL. All six ordered source roles→third target. Context labels used
only to construct FIT simulation folds and post-hoc held evaluation, never
as query gate inputs. Source A observed, actual B separately read at exact
selected offsets, target Y withheld until locked forecasts. Related sensor
views from one actor/window not independent witnesses.

## Source-only candidates
* Nearest actual FIT source Euclidean in standardized coordinates; one
  actor whole-held FIT OOF calibration 90th percentile support threshold.
* Regularized Mahalanobis norm under FIT covariance with same threshold
  protocol, compact d-by-d inverse, no source exemplar needed at serve.
* Gain trained on simulated region **and actor** shifts: for every FIT row,
  simultaneously remove its actor AND declared FIT region (activity);
  nested actor-only ridge selection within remaining independent groups,
  error difference first vs joint forecast in that fold's target scale.
  Gain regression uses only fold-local first-source standardized geometry
  and nearest/Mahalanobis distances, fixed regularization. Every FIT row
  exactly once; actual HELD context labels never consumed by gate.
* Shift-gain (+positive score gate) with/without both source support checks.
* Additional strict no-support gain control isolates new CAL selection
  from OOD geometry; original CSA49 gain/norm and full joint/fusion/first
  retained unchanged, no tuning new threshold after held results.

Independent CAL fixed upper half score threshold plus hard integer
floor(n/2) cap. A new candidate must improve first-only MSE by >=5%, have
all CAL actors represented in selected set and do at least as well as
strong random (best of three predeclared hash draws, exact matched read
count per CAL actor). In HELD same matched random budgets stratified by
actual actor and evaluation scope for diagnostic only, never serving.
Explicit source-side refusals do not parse or request B. No output changes
to unselected first predictions. Extra target/second source audit after
forecast lock estimates utility rejected; this is audit-only unavailable
to serving. Exact sparse B reads and efficient contiguous always-both
controls charged; full source integrity audit after lock separately
reads B/Y.

## Results
Results file records role/split-level accepted CAL, held error, second
read/byte counts, support rejection fraction and whether exact full-audit
B would improve forecast; repeated arm outcomes not independent trials.
No novelty-dependent factual claim. 
72 split/role panels, 4,464 summaries, 178,560 repeated arm row predictions.
Mean panel normalized RMS known / omitted activity:
| Gate | MHEALTH | PAMAP2 |
|---|---:|---:|
| first-only | .4564 / 1.0211 | .6702 / 1.2428 |
| always joint | .3830 / 1.0307 | .6295 / 1.2236 |
| always FIT-fusion | .4057 / .9915 | .6214 / 1.1803 |
| prior gain | .4061 / 1.0409 | .6369 / 1.1906 |
| prior norm | .4399 / 1.0109 | .6465 / 1.2080 |
| strict gain, no support check | .4146 / 1.0523 | .6473 / 1.2161 |
| nearest+gain | .4195 / 1.0495 | .6630 / 1.2412 |
| Mahalanobis+gain | .4135 / 1.0524 | .6583 / 1.2380 |
| simulated-shift gain | .4317 / 1.0388 | .6508 / 1.2259 |
| shift gain + both supports | .4353 / 1.0544 | .6629 / 1.2414 |

Strict no-support gain active22/36 and10/36 vs original29/36 and21/36.
Nearest20/36 &6/36, mahal23/36 &10/36, shift15/36 &7/36, combined10/36
&4/36. Omitted MHEALTH prior gain42.4% reads vs strict36.5%, nearest16.8%,
mahal19.5%, shift24.9%, combined7.4%; PAMAP2 25.5%,13.0%,5.4%,8.7%,10.0%,
2.0%. Reduced acquisition is not reliable harm mitigation. On omitted
MHEALTH nearest rejects53.3%, combined83.3%, including345/518 beneficial
actual B outcomes (repeated panel rows) with summed standardized MSE
utility +105.49/+128.65 rejected. PAMAP2 nearest support rejection loses
92 beneficial rows despite net rejected utility -8.81. A source support
guard is not a useful proxy for information gain. Strongest matched
random (lowest mean among three held arms, not oracle per row) beats
all new MHEALTH omitted candidates (e.g. combined1.0297 vs gate1.0544).
For PAMAP2 strict gain1.2161 vs best random1.2284; shift gain1.2259 vs
1.2315, but simple prior gain1.1906 and always fusion1.1803 better.

Extra numeric storage per method (not authority): Mahalanobis648B
(mean/scale, 8x8 inverse, threshold), nearest10,376B MHEALTH/5,256B PAMAP2
(actual FIT exemplars), shift family10,984/5,864B. No-support control
requires zero extra source geometry. All builds charged shared source/shift
fit overhead (median393/237ms including actor×context nested prediction
refits); simple geometric controls require no simulated shift training in
standalone deployment. Results artifact reports actual evaluated retained
full family and per-method numerical bytes. No energy or physical/native
benefit claim. Best choice is not to activate these OOD gates.

## Actual HKB integration
Strict CSA49 current support revalidation and identical serving arithmetic
factored into a private helper; existing CSA49 default/public proof
unchanged. New exact proof binds explicit caller-declared FIT numerical
region partition (not semantics), complete current support frame digests,
base model, source support model and CAL/strong-random gate. Every serving
invocation re-extracts current exact support, verifies source group
independence and both model/gate digests, requires selected CAL improve
training mean as well; only reads B after current first source and
source-only support check with hard cap. No second-packet parse on refusal.
Same first prediction, source pins, source roles, and decision SHA as
prior CSA49 first-only for exact same actually read source. Separate policy
proof SHA records new support decision; no factual admission and no native
runtime change. Missing/invalid selected source common exact refusal path
unchanged. Controlled HKB shifted first coordinate is authored query-local
fixture only, not a sensor or verified fact; rejected B doesn't prevent
the old independently qualified numeric first forecast.

Five new focused tests plus all six previous sequential tests passed. Exact
72/72 replay source/prediction commitments with final strict-gain control.
Focused tests cover shifted source refusal before B parse, exact first-only
row/source receipt, hard cap, cold current proof, independent CAL random
stronger => zero B, forged support/grouping and current intermediate revision
refusal. Actual HKB controlled benchmark uses four seeds × four support
methods and exact current proof, independently authored synthetic fixture;
see compressed result for measured bytes/calls/CPU and cold parity.
Actual HKB 16 arms, 192 held rows, only one CAL-active arm, all16 exact
detached cold;186/192 first-only rows exactly prior first-only source receipt,
16/16 controlled shifted queried row excludes second read (including gate
inactive). Mean second reads0.375 vs CSA49 prior3.5, total120.375 vs123.5,
169.4k vs173.9k receipt bytes. Median current serving853 vs392ms,
extra simulated shift refit/support proof dominates; no latency benefit.
Numerical RMS .03204 vs prior .03196. Controlled shift test asserts
source-support-specific rejection for nearest/Mahalanobis/combined, not
that a particular shifted source label is factual or that all shifts
harm second-chart usefulness. Mathematical and engineering result only.
