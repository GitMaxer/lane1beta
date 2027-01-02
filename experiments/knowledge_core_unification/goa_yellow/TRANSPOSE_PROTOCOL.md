# GOA-YELLOW · independent immutable transpose constructor

Locked before implementation/evaluation. Previous GraphBuilder and
CompatibilityGraph remain unchanged. New separate opt-in frozen subclass
must enforce original documented invariants, not skip constructor
validation. Same IDs/rows/forbidden tuple semantics; type identity differs,
field/API parity expected. Exact symmetry by independent bit-matrix
transpose (positive and forbidden matrices separately).

## Mathematics and accounting

Pad n×n row-bit matrix with zero rows/columns to power-of-two N≥n (N≤512).
At stage s=1,2,4,..., exchange the row-index bit and column-index bit
corresponding to s: for each pair of rows differing by s, retain the
equal-bit quadrants, exchange mismatched quadrants with shift s. Mask
patterns partition the N columns exactly. After all bits exchanged,
entry (i,j) becomes (j,i); comparison against original rows and all
padding zeros proves exact symmetry. First independently validate tuple
shape, unique nonempty IDs, integer nonnegative in-range masks, no self
or positive/forbidden overlap, same as original. Zero matrix not exempt
from proof. No asymmetry tolerated, even with even directed counts.

Use metered builder entrypoints with identical prior ID/receipt/explicit/
direct ingestion. Precharge entire new constructor before invocation:
same declared shape/ID/row-validation scalar/word convention as old,
explicit padded-width transpose mask generation, row/padding allocation,
every row-pair stage swap, full transpose comparison for each of the
two matrices. Padding word width ceil(N/64), separately from n width.
No hidden cached masks, unmetered matrix copy or unsafe dataclass bypass.
Immutable subclass constructor itself validates; metered wrapper required
for budgeted contexts. Both constructors' declared units are logical
operation schedules, not measured hardware instructions, HKB read cost,
or ATP. Graph type distinct and opt-in; no default activation.

## Correctness

Independent naive transpose oracle on all binary n×n matrices n=0..4
and random asymmetric/non-power-of-two shapes to512; compare original
CompatibilityGraph vs new acceptance and exact field parity on all
3-state directed pair assignments n=0..3 (including asymmetry), random
invalid self/range/overlap/type/ID/tuple cases, explicit symmetric random
graphs up to512 with sparse/dense/forbidden-heavy and awkward padding
sizes. Exact work budget passes, one less refuses, zero budget refuses.
Frozen immutability and prior operators/audit work on opt-in subclass.
Actual pinned HKB typed Map classified fixtures through same receipt
builder; compare original masks and stale/foreign upstream boundary.
No HKB write or new authority.

## Fresh comparison

Seeds 7101,7103,7107; sizes 6,16,30,64,100,128,255,512;
families sparse positive .05/forbidden .05, dense positive .75/forbidden
.05, forbidden-heavy positive .05/forbidden .85, functional slots/value
buckets (cross-value hard forbidden, duplicate same-value positive,
cross-slot positive .30, other missing forbidden .15). Same original
classification + explicit-pair list + immutable masks input, canonical
order. Compare old exact GraphBuilder precharge vs new transpose builder
for closed receipts, explicit pairs and already supplied direct masks;
same ingestion included, constructor subcharge isolated. Direct-mask
route does not claim avoided assembly. Record old broad shape reserve
only for historical context, not primary comparison. Whole construction
work, actual constructor work, padding size, same classification plus
build; observational wall time. Every route parity and exact cap/one-less
check. Report family/size regressions, small shapes and padding costs.
Primary pass requires strict less aggregate total build work with
equivalent validated graphs; no blanket replacement if some classes
regress. Keep opt-in and do not infer native throughput.
