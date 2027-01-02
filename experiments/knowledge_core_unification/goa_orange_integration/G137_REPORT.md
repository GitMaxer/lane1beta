# G137 — inventory size diagnostic: improve honesty, not false certainty

Same locked G135 directed sensory model and source CAL/HELD runs, no HELD tuning. 12 panels; actor groups repeated across whole corpus, disjoint within each. Exact worst rank/N rational conformity, group-max independent actor calibration, CAL deterministic subsets keep observed match and same actor group. 2/2 focused exact ties, insufficient group and refusal tests. Coverage below is descriptive, not factual or exchangeability guarantee.

| scope | queries | absolute rank groups /132, mean set size | normalized gap | fractional rank (unguarded) | fractional cardinality guard | CAL subset fractional |
|---|---:|---|---|---|---|---|
| known |1554|123,11.169|112,10.419|123,11.221|125,11.301|132,11.798 (full)|
| unseen |782|132,5.936 (full)|105,5.182|117,5.518|132,5.936 (full)|132,5.936 (full)|
| mixed |2336|34,11.254|97,15.916|113,16.737|132,17.717 (full)|132,17.717 (full)|

Fractional unguarded mixed improves group coverage 25.8% absolute rank /73.5% normalized gap →85.6% but grows candidate set to94.5% of inventory; below target90% and every mixed query has unsupported candidate cardinality. Guard explicitly refuses all2336 mixed and all782 unseen queries, returning complete candidate inventory; 104/1554 known queries outside explicit observed cardinalities also refused. No normal-domain confidence attached to these sets. Using subsets of CAL sizes4/6/8/10/12 drives group-max fractional threshold to 1 (all candidates on every held scope); it is useless as narrowing strategy. Subset support still does not cover any mixed inventory. This negative result motivates additional current evidence / domain-specific actual CAL, not an automatic numeric threshold or HKB guess. Fractional exploratory sets are optional detached diagnostics; no default or native changes. Subject to exact current source role/context support, size support alone still cannot establish exchangeability.
