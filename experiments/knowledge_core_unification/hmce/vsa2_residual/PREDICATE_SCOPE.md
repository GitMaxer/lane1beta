# Independent actual native predicate-domain qualification controls

Alternative scope experiment to Wave15 root's bound microfield prototypes.
No predicted scope is passed to the scoped orientation bank, no fact/read
authority, no native physical learning. The experiment evaluates whether
the entire observed between-mention span can distinguish declared
artifact-transfer / ordinary active-passive / outside-domain predicates,
including same marker hard negatives. Authored mention positions and
source-domain labels are explicit. Native BPE/VSA token views and normal
temporal path used, full original GPT2 assets. Seeds 8347/8353, CPU 2×128
Flat, clocks0. Each seed 456 distinct lexical IDs, 1,345 actual token
observations and 14,592 temporal events.

Fit/calibration/held-new have disjoint predicate families (40/30/40),
template counts 48/36/48. Active/passive variants of a verb share one
aggregate fitting weight. Repeated same-template identities are
separate seen-template tests, never counted independent novel predicate
evidence. Compare nearest-class template and family-weighted ridge with
marker64, mean64, whole256 (first/last/mean/position-bound span) and
equal-information repeated whole512. Unknown examples are an explicit
contrast class. Fit and calibration fixed before held results. Calibrate
margin and nearest training support distance on independent predicates,
no wrong or unknown admissions and ≥50% known coverage required.
Correct/wrong/refusal and unknown acceptance are separate.

## Results

Held novel predicates per seed: 32 known /16 unknown. Marker ridge raw
correct31/32 in seed8347 but false-admits all16 unknown; seed8353 raw
24/32 and12/16 false. Both marker gates refuse all. Mean and whole-span
ridge/nearest can pass calibration in 8347, but none pass in 8353.
No gate is qualified for open-world serving in this stress.

| Novel predicates, seed8347 | Correct / wrong / known refused | False unknown /16 |
|---|---:|---:|
| Mean64 ridge | 16 / 0 / 16 | 3 |
| Mean64 nearest | 16 / 0 / 16 | 4 |
| Whole256 ridge | 21 / 0 / 11 | 6 |
| Whole256 nearest | 20 / 0 / 12 | 5 |
| Whole repeated512 | Same as 256 respective arm | Same |

All those accepted gates had zero calibration errors, showing actual
held false scope admission despite that filter. Greater span content
can improve raw/conditional discrimination, but not reliable unseen
predicate qualification here. Equal-information width repetition changes
no decisions. Scope labels were **never** converted to observed receipts.

An exact context-key control uses native between-mention vector bytes
and two distinct authored source observations of each fit template.
It gets 64/64 known contexts with new identities, zero unknown false
admission, while refusing all 64 novel known contexts and 32 novel
unknowns. Useful bounded source witness mechanism, not semantic scope
discovery. Group/source labels are declared fixtures, not authenticated
independence. Actual ambiguity/predicate authority must remain separate
from numerical matching.

This is independent evidence, not a direct matched comparison to the
root's microfield data/gates; model classes, holdout families, and
threshold policy differ. It supports the next need: better
source-qualified predicate/role typing and conservative unknown handling,
not blanket width growth or relabeling inferred scope as observed.

Run:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.hmce.vsa2_residual.predicate_scope_probe --root . --assets /path/to/asset_root --seeds 8347 8353
```
