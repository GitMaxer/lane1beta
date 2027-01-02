# Minimal nested conditional source-exclusion cuts

**Detached diagnostic mathematics.** This does not disable a real source,
alter HKB, assert negative facts, infer reliability, or permit physical
execution. Actual U16-compatible HKB core pinned by Git blob
`c12d8d80ba42bc11f46d0aafb0dc9f00253e2f31`. Existing source operators
are unchanged.

## Exact semantics

For a target value with a currently observed head group, consider every
eligible nested conditional proof under the existing source diagnostic:
all observed leaves and guards are compatible with the union of selected
Law.sources (training/fit provenance); the observed head group is independent
of both; optional pairwise leaf disjointness and explicit caller exclusions
hold. Current selected law fit-version pins are separately validated.
The unfiltered typed proof/catalog is strictly current and conflict-free
before any diagnostic exclusion. Actual observed heads and conflicts are
never removed or hidden.

For each eligible proof P define its source footprint
`F(P) = {actual head group} ∪ observed body/guard groups ∪ union selected Law.sources`.
Under the existing explicit source diagnostic, a proof survives exclusion C
iff F(P) and C are disjoint. Thus removing all *eligible independent
conditional derivations* is exactly the hitting-set problem over all current
footprints. Inclusion-dominated footprint supersets may be removed safely:
every cut hitting the smaller footprint also hits the larger. If caller
protects groups from diagnostic selection, project every footprint onto the
allowed cut universe only **after** exact full provenance/fit/head compatibility
is computed. An empty projected footprint certifies an uncuttable eligible
proof under these restrictions; it is not an empty cut. Explicit baseline
exclusions remain active, not counted as new cut groups.

Producer existing complete source-mask antichain and independently constructed
witness-free full source table agree exactly on minimal projected footprint
family. No assumed projection of source compatibility. Incremental Berge
transversal recurrence enumerates all inclusion-minimal hitting sets within
declared cardinality bound: retain a prior minimal transversal that already
hits a new edge, otherwise expand it by one vertex of the new edge and remove
dominated supersets. Independent uncovered-edge branching must agree (every
future transversal must select at least one group of any uncovered edge).
Both are fully metered, bounded, and exponential worst-case. No claim of
polynomial or global unrestricted enumeration.

Every returned cut and each immediate subset is independently requalified
against the **original current catalog and Map**, through existing fused
source batches (strict unfiltered proof, current exact independent exclusion
table including negative outcomes, and current positive witness verification).
A cut is accepted only if no eligible conditional witness remains; every
immediate subset must have an independently qualified surviving actual
footprint, giving inclusion-minimality evidence. Requalification requests
are deduplicated and packed into a same-call batch. An external verifier
replays the complete current cut certificate and rejects omitted cuts/footprints
or stale pins. Any incomplete budget exposes no qualified cut set.
Unknown target, unobserved conditional head, no eligible conditional proof,
protected uncuttable proof, and no cut within cardinality are separately
represented. The observed head itself can still be a current HKB fact.

## Fresh actual HKB evidence

- 48 small nested competing proof fixtures, independent literal proof-tree
  enumeration and exhaustive subset oracle: all exact; 128 minimal cuts.
- Strong comparator: existing same-call fused source batch exhaustive masks
  in cardinality order with exact monotone pruning of supersets of established
  smaller cuts. Uses current witness and exact exclusion table for every
  evaluated mask. No weak no-verifier comparator.
- Symbolic work 304,981 vs exhaustive 4,379,674; including caller pin/catalog
  issue 311,141 vs 4,385,834. Work savings reflect the skew of difficult cases
  (paired median .730×), 46/48 faster. Two no-eligible-proof cases slower;
  retain cheap plain current source diagnostic when only support is asked.
- 267 independently requalified masks vs 4,195 exhaustive masks.
- 24 fresh scaling worlds with up to 16 competing nested paths and
  independent exact proof/cut oracle; 50 bounded cuts, symbolic 24/24,
  exhaustive 18/24 at 1M total. Paired 18 median .144× logical verification
  work; guarded 16 path example 34,773 vs 561,585 (16.15× lower).
- Actual matched total work including caller pin/issue:

| Total logical cap | Symbolic cut qualification | Strong exhaustive batch |
|---:|---:|---:|
| 8,192 | 0/24 | 0/24 |
| 32,768 | 12/24 | 4/24 |
| 131,072 | 22/24 | 10/24 |
| 524,288 | 24/24 | 14/24 |
| 1,000,000 | 24/24 | 18/24 |

## Independent prospective transfer

32 new mixed nested sibling Cartesian proof fixtures, randomized shared
source and fit-overlap constraints, observed intermediate alternatives,
guards, pairwise and protected/head-group settings. Independent raw proof
tree and bounded subset oracle: all 32 symbolic exact, 59 bounded cuts,
18/32 strong exhaustive exact at 1M. All 18 paired faster, median work ratio
.150× (.151× including common caller issue); total paired 732,345 vs
5,542,047. No oracle errors on any completed attempt.

| Cap incl caller issue | Symbolic | Exhaustive |
|---:|---:|---:|
| 16,384 | 2/32 | 0/32 |
| 65,536 | 17/32 | 3/32 |
| 262,144 | 26/32 | 10/32 |
| 1,000,000 | 32/32 | 18/32 |

Five actual pytest groups include 100 randomized independent full small dual
oracles, source-group/fit sibling overlap, protected groups, explicit head
group, pairwise mode, unknown/unobserved/no eligible, stale fit and actual
conflict, forged omitted cut/footprint, exact cap boundary. Initial version
before merging baseline mask into requalification batch is preserved as V1
benchmark; final reports charge all base, alternative, dual, batch and caller
issue work. No runtime/native activation.

## Scientific grounding

- Murakami and Uno, *Efficient algorithms for dualizing large-scale
  hypergraphs*, Discrete Applied Mathematics 170 (2014), 83–94:
  https://doi.org/10.1016/j.dam.2014.01.012 — exact minimality checks and
  pruning for transversal enumeration.
- *An incremental algorithm for computing the transversal hypergraph*,
  Annales Mathematicae et Informaticae 58:
  https://ami.uni-eszterhazy.hu/uploads/papers/finalpdf/AMI_58_from147to159.pdf
  — reviews and develops incremental transversal methods. Here the
  knowledge-specific innovation is the exact current eligible proof footprint
  hypergraph, not a claim of inventing Berge's algorithm.

Recommended optional/default-off operator for provenance sensitivity,
robustness diagnostics or selecting future evidence investigation. It does
not choose a factual source to discard.
