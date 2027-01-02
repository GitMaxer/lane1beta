# GOA-Orange · CSA-03: independent target-context witness

**Status:** detached, candidate-only research component. CSA-02 exposed a
critical boundary: a robust map qualified on known overlap still made
large errors on 108/108 intentionally unseen contextual exceptions. A
calibrated map is not proof of applicability everywhere. This stage uses
an *additional independent observation*, not geometry alone, to falsify
a proposed projection for a particular target.

## Mechanism

A caller provides one explicit witness packet per entity. The map is
first requalified using the existing source-current batch reader.
The independent HKB query must have the exact target scope, context, time,
predicate and directional roles of the homogeneous target chart, and its
observed target must match the precise HKB entity anchor digest. The read
must supply exactly the requested facet subset, and its declared source
groups must be disjoint from all map FIT (including withheld), CAL, and
source-point groups. Unknown/conflicting/foreign/stale witnesses withhold
the prediction. A full query accidentally substituted for a partial
request is refused, not silently used as evidence.

For each witnessed facet the module compares the predicted 2D tangent
coordinate to the HKB's observed value. If any exceeds fixed tolerance,
the map-specific candidate is withheld; original observed fact and exact
source receipts remain unchanged. If a partial witness agrees, output
storage explicitly separates the actual observed coordinates from the
*uninferred by HKB, candidate-only* unobserved coordinates. Neither the
partial agreement nor a geometry confidence grants authority. A full
witness leaves no inferred coordinate at all.

FIT-only active priority chooses the facet with highest mean squared
residual in the already-known **withheld FIT** exceptions. It does not
inspect CAL or held target values, and selects before the requested
witness read. With no known exception it falls back to existing label
order. A changing exception domain needs a different witness or the full
read; semantic geometry alone cannot infer its cause.

## Equal-call A/B

Run `OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_cross_space_witness`.
Six independent seeds × two chart widths (4,8) × four regimes (clean,
same hidden changed facet in FIT and HELD, a *new* hidden changed facet
in HELD, isotropic change) = 48 panels, 1,152 held points total. The
target held queries and independently declared partial witness events are
absent from FIT/CAL atlas. Synthetic source groups exercise actual HKB
contract, not physical independence/authenticity. All 48 base maps pass
independent CAL. Four alternatives: active FIT-residual facet, fixed
first facet, uniform random per entity (deterministic seed), or **full
target read**. Each uses precisely one HKB read per held entity.
Projection/witness tolerance .045 predeclared. Full control gives real
observed coordinates regardless of map consistency.

| Width | HELD change (36 actual exceptions per non-clean regime) | Detected active / fixed / uniform / full | Large unobserved errors active / fixed / uniform / full |
|---:|---|---:|---:|
| 4 | Same facet as FIT exceptions | 36 / 12 / 22 / 36 | 0 / 24 / 14 / 0 |
| 4 | New facet | 0 / 24 / 14 / 36 | 36 / 12 / 22 / 0 |
| 4 | Isotropic | 32 / 33 / 35 / 36 | 4 / 3 / 1 / 0 |
| 8 | Same facet as FIT exceptions | 36 / 6 / 9 / 36 | 0 / 30 / 27 / 0 |
| 8 | New facet | 0 / 24 / 10 / 36 | 36 / 12 / 26 / 0 |
| 8 | Isotropic | 32 / 26 / 29 / 36 | 4 / 10 / 7 / 0 |

No false conflict or large unobserved regular-target error for any mode
on these authored panels; all compatible observed coordinates match the
oracle within 1e-14. Clean panels are also complete with zero false
conflicts. But the negative boundary is decisive:

- Stable exception facet: active 72/72 vs fixed 18/72, uniform 31/72.
- New exception facet: active **0/72** vs fixed 48/72, uniform 24/72.
- Isotropic: active 64/72 vs fixed 59/72, uniform 64/72.
- Aggregate detected **136/216 active, 125/216 fixed, 119/216 uniform,
  216/216 full**. Thus FIT-informed one-facet priority is useful only
  under a sufficiently stable exception pattern, not a universal default.
  Full read remains strongest when attainable. A compatible observed
  subset must never promote the unobserved remainder to fact.

Each comparator performs exactly 3,264 map requalification HKB calls
plus 1,152 witness HKB calls and 1,152 inspected HKB event IDs. Partial
measurement therefore gives **no API-call or inspected-event saving**
over full read in the current HKB interface. Actual canonical witness
packet+frame bytes are 832,166 (active partial) vs 814,133 (full) at
4D, and 832,510 vs 939,753 at 8D (11.4% fewer at 8D but 2.2% more at
4D). Source-name lengths differ, so this is not a general compression
law. The end-to-end local CPU timing medians vary by panel; no robust
latency advantage is claimed. A partial query is appropriate when
the full sensor observation truly is not obtainable/has an external
measurement cost (not modeled by this experiment), not as a substitute
for an equally cheap full HKB fact.

## Tests

`OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_cross_space_witness experiments.knowledge_core_unification.goa_orange.test_cross_space_robust experiments.knowledge_core_unification.goa_orange.test_cross_space -v`

18 combined true-HKB tests cover exact observed vs candidate separation,
independent groups, wrong context/identity, substituted full read,
stale source before further read, full witness no inferred remainder,
unknown new-facet failure shown rather than hidden, and prior contracts.
HKB canonical journals byte-identical across all evaluations. No fact
admission, source rewrite, graph search, native runtime activation, ZAP,
ASAP or decoder changes. No claim of natural-language transfer.
