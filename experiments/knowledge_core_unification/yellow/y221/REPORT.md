# Y221 — independently verified Y220 opportunity-aware direction

**Qualified detached same-state comparison. Strong diagnostic positive,
not a new native trajectory or promotion.** The exact GitHub Actions
artifact from Y220 commit ca66f4d95f9b213c2190eb06978015cd5219ad0c,
[workflow 52759886178](https://github.com/GitMaxer/lane1beta/actions/runs/52759886178),
artifact 18245811253, 289,593 bytes, SHA-256
31d4dd5fbc0465cbfc132a435672f48a0a9614b81c02497e998725e86cf69eb7,
is preserved here. Three focused synthetic tests passed; the main Tests
and Python syntax workflows passed. Original full archive receipts and
actual W chain reconstruction were replayed for all four original
stock/sorted cohorts, each mode 46 actual ONSET states. This archive was
independently aggregated again using Y192 original before/native-after
margins and exact matched lesson IDs/weight-before hashes, rather than
trusting the solver's internal report. All 46 reference clone digests
match across modes.

| Local metric | Scalar | Y219 | Y220 teacher held | Y220 scalar teacher floor |
|---|---:|---:|---:|---:|
| Opportunity deficit | 3.989787 | 2.985745 | 2.648052 | 1.406355 |
| Negative→positive source transitions | 47 | 52 | 52 | 53 |
| Teacher dot sum | 156.092724 | 171.689552 | 171.689550 | 164.496854 |

Original unprotected local transitions: 58. Across 719 opportunity
row-events, strict teacher branch cuts residual opportunity deficit by
11.31%, while the explicit scalar-alignment tradeoff cuts it by 52.90%
relative to Y219 (64.75% vs scalar). The strict branch keeps teacher
alignment to 1.22e-6 total difference; the tradeoff reduces Y219 teacher
dot 4.19%, remaining 5.38% above scalar overall. This tradeoff is not
teacher Pareto dominance; both arms preserve the all-source reference
margin tolerance and all already positive reference decisions. Both
accept 13/46 opportunity candidates, unchanged full-radius reference
for the other 33. Zero positive decision losses relative to Y219,
zero source margin regressions beyond 3e-5, all recovered floors at the
preregistered tolerance, unchanged original 15 positive-to-nonpositive
crossings among previously unprotected sources. These are row-event
counts, not independent memories or alternate generations.

## Critical preregistered source, actual same-state clone

3803 historical sorted, first diverging ONSET
wave7-7-train-1-5-giver-0, source train-2-2-giver-0:

| Direction | Source margin |
|---|---:|
| Prior W | −0.2233170195 |
| Original native write | +0.0503061271 |
| Scalar protection | −0.1377330966 |
| Y219 | −0.1377331894 |
| Y220 strict | −0.1376290184 |
| Y220 controlled teacher tradeoff | **+0.0099999977** |

This is the source whose first lost recovery opportunity led to the
Y195 failed memory target. The tradeoff recovers it in the actual cloned
W while maintaining all source floors and nonregression at this state.
Its teacher dot is 1.73071049 versus scalar 1.25138283 and Y219
2.94402581; the sacrifice relative to Y219 is substantial here and
must not be hidden by totals. A changed subsequent history can still
destroy this recovery, especially at STOP, so no claimed held rescue.

## Cost and decision

Complete detached proposal comparator (includes duplicate Y219
calculation in the experimental wrapper) on this CI machine:
strict 3.323→8.447 s aggregate, median 25.26→78.36 ms;
tradeoff 3.339→8.327 s, median 24.21→78.02 ms.
Not whole-organism runtime; future work may avoid duplicate reference
calculation. This is worth a carefully controlled follow-up on actual
Y195 24 states and then a native test with both teacher-floor arms
and STOP chronology, but not a default policy.

Run independent verification:
```bash
python experiments/knowledge_core_unification/yellow/y221/audit.py \
  experiments/knowledge_core_unification/yellow/y221/ci-result.zip
```
Report data in independent.json; original artifact retained byte-exact.
Only Yellow changed. No source/owner authority added, no native or
free-speech effectiveness asserted.
