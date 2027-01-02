# G14 — Witnessed interval-censored effect geometry

G11 deliberately refuses non-point effects. G14 is a separate explicit interval learner rather than replacing intervals with fabricated exact outcomes. From current HKB frames, retain the exact interval intersection, unit, endpoints and independent source/group lineage. Fit positive chart weights by convex squared distance to interval plus ridge to positive prior; independent CAL chooses whether the interval arm qualifies. Midpoint, lower endpoint and upper endpoint are **numerical controls only**, never asserted facts. All receive the same observed FIT/CAL groups, chart, dimensionality and numeric model bytes. Promote interval only if CAL interval-violation score improves ≥2% over all three point-diagnostic controls and untrained prior. Broad or contradictory evidence never silently provides confidence. Revocation of any used effect read invalidates the candidate. Existing point-only API unchanged.

Actual HKB KnowledgeBody.read/Frame, six independent synthetic law fixtures × four censoring regimes, each with disjoint 48 FIT,20 CAL,24 exact HELD outcome pairs. Same 4D diagonal geometry / 136 B; exact held values independently read only after frozen CAL gate. Fixture author supplies controlled squared-outcome interval; not proof of natural causal measurement or native semantics.

| FIT interval regime | Interval median HELD RMSE | Best point diagnostic HELD RMSE | CAL promotion |
| --- | ---: | ---: | ---: |
| Mixed asymmetric directions | **.00577** | midpoint .01778 | 6/6 |
| One-sided asymmetric | .01140 | lower endpoint .00254 | 0/6 |
| Symmetric | .01201 | midpoint .00104 | 0/6 |
| Broad uninformative | .04196 | positive prior .04196 | 0/6 |

144/144 source-qualified held projected predictions from the promoted mixed-censoring worlds agree with exact held target-coordinate calculations, while all 18 nonpromoted panels explicitly refuse applying interval geometry. This is stronger than treating lower/midpoint/upper as truth. It is not a universal advantage: the simple point-derived numerical comparators are much stronger on the one-sided or symmetric fixture, and broad data cannot identify useful weights. Per regime 2,736 setup HKB reads, actual ranked reads and separate held audit counters in JSON. No native/HKB factual writer.

3 new tests: zero-width objective agreement with existing positive point fit, actual HKB mixed intervals+current receipt refusal, broad no-gain refusal. Exact point G11 tests still pass.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange_integration.test_interval_metric -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_interval_metric
```
