# G60 — few-shot context relation transforms: lexical retrieval negative

Direct observed WordNet3 noun hypernym and part-meronym pointers, explicit
support pairs in local lex context, largest support's entities disjoint from
every evaluation query/candidate. No traversal, link completion, or
assertion about unspecified distractors. TransE/RotatE motivate local
translation/phase transforms; these are **not** their globally trained
entity embedding methods. All controlled methods receive same 64D lexical
coordinates and local observed pair budget; raw128 and global full affine
as explicit larger representation/training controls.
Unitary synthetic plane rotation and orthogonal/affine local-span sanity
2/2 tests. Frozen CAL gate SHA df74c1c06e265ead20caa8016190d43e191fbd92ba324315b75198133d8bf816.

0/18 local geometry promotions across 3 new category-disjoint splits,
2 relations, 3 support budgets. Each final held group is category-disjoint
from global FIT/CAL; local support examples actual known pairs, separate
from query/candidate entities. 576 observed hypernym queries and 558
part-meronym per budget, repeated same query sets across K.

| Relation / support | CAL-chosen strong simple held MRR | Hypothetical CAL geometry MRR | Raw64 | Strong raw128 audit |
|---|---:|---:|---:|---:|
| Hypernym / 8 | .2815 | .2807 | .2819 | .4005 |
| Hypernym / 16 | .2815 | .2827 | .2819 | .4005 |
| Hypernym / 32 | .2809 | .2748 | .2819 | .4005 |
| Part-meronym / 8 | .3221 | .3184 | .3193 | .4270 |
| Part-meronym / 16 | .3221 | .3152 | .3193 | .4270 |
| Part-meronym / 32 | .3193 | .3145 | .3193 | .4270 |

Raw128 top1 .278/.308 vs raw64 .182/.223. This tests one fixed random
64D projection of lexical features, not a proof against all 64D encoders.
The clear practical lesson is not to force richer knowledge into the
navigation cue or mistake rotational algebra for learned semantic evidence.
Fixed 64D complex coefficient operator (512B equal translation) mostly
matches simple controls but does not pass CAL; unitary phases256B often
weaker at small support, same-budget rank4 affine/orthogonal3,200B no
consistent benefit; dual16 17,408B. No new default, no claimed semantic
or native gain. Provenance inventory hashes, explicit observed pointer
counts, per-context memory/CPU/metrics and exact model FIT hashes saved.
