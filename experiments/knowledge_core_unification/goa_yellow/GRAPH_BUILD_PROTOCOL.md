# GOA-YELLOW · exact precharged graph construction

Locked before implementation/evaluation. Current root FactGraph classifier
and CompatibilityGraph remain unchanged. Graph construction is distinct
from current-HKB view/closure authentication and pair classification.

## API and obligations

Separate builder accepts (1) complete ordered pair receipts for all
canonical unordered ID pairs, including unknown; validates count/order,
relation enum, duplicates/foreign IDs before constructing masks; (2)
already classified explicit compatible/forbidden edge tuples; accepts
unknown-by-omission only as a **structural** graph, not closed current HKB
proof; (3) direct immutable masks, also structural only. Only path (1)
checks complete receipt coverage, and even it does not authenticate that
the supplied classifications are HKB-correct. Root must separately pin
qualified current view/generation and same-source pair classifier.

No bypass of original validated CompatibilityGraph constructor. Validate
bounded immutable shape, exact nonempty unique IDs, coordinate range,
self/duplicate/overlap, symmetry; direct mask validation via precharged
original constructor. Charge all loops and allocations in declared
logical scalar/graph-width-word schedule before use; before calling
unmetered original constructor, precharge its entire bounded internal
shape/id/row/directed-edge validation schedule based on actual validated
row bit counts. Invalid oversized integers rejected by bit_length before
popcount/constructor. No unbounded iterables, hidden constructor work,
or executable graph on cutoff/refusal. Builder work distinct from HKB
row/pair checks, prior search/audit and biological ATP.

For explicit pairs, include ingestion and constructor costs. For complete
receipts, include all receipt replay including unknown. For direct masks,
report mask-only validation/construction only if masks already supplied;
also measure explicit precharged mask assembly cost on the same fixtures
and combine when assembly is required. Do not claim savings by moving
unmetered work into classifier. Provide a remaining-budget API usable by
root before graph creation, no mutation of classifier or repository.

## Validation

Exhaustive all undirected three-state pairs on n=0..4, and random
n=5,8,16,64,128; equality with original validated CompatibilityGraph
for all routes; exact budget boundary, one less refuses, zero refuses;
invalid duplicate/reordered/missing/foreign pair, unknown classification,
self, overlap, asymmetric/malformed/out-of-range masks, unbounded-input
shape. Actual current HKB typed Map pair classifications from at least
three distinct authored fixtures (functional repeated/conflicting,
same-source typed join, multi-scope/foreign rejection); pin HKB core
source and original version. Retain all original verifier/operator tests.

## Fresh budget panel

Seeds 6101,6103,6107; n=6,16,32,64,128; four synthetic families:
sparse positive=.05, hard forbidden=.05; dense positive=.75,
hard forbidden=.05; forbidden-heavy positive=.05, hard forbidden=.85;
functional-clash groups (four slots, three value buckets; same-value
duplicates positive, cross-value hard forbidden, cross-slot positive=.3,
other absent conflict=.15). Vertex ordering permuted; complete receipts
canonical order wrt graph ID sequence. Explicit edge/mask input comes
from same classified pairs; no rerunning truth classifier. Old menu
reserve 3n+4*all_pairs, identical classification n+all_pairs for all routes.
Record full exact builder work, mask-assembly+direct builder where
necessary, original shape reserve plus same classification, constructor
subcharge; compare old reserve as budget-accounting figure, not measured
CPU time. Observational wall timings separate. Report all routes/cases,
including failure if new safe precharge exceeds old reserve. No universal
speed claim or post hoc selection. Goal is transparent actual-shape
budgeting and qualified improvement where evidence supports it.
