# Structural block-copy Theta + contextual mutable M on actual native sensory vectors

This detached follow-up responds directly to the failed low-rank role
transfer and the false new-template admission in NATIVE_RELATIONS.md.
It is **not** a new native parser, fact store, physiological mechanism
or generator. It uses actual Flat BPE/VSA/normal temporal sensory inputs
(seeds 8311/8317, 2×128 CPU). The four 64D blocks are the previously
authored mention-separated interface: first mention, last mention,
non-mention mean and signed order. Known mention positions are supplied
by the fixture, not learned. The mandatory explicit wire schema is
`hmce2.authored-mention-slots.v1`, not an arbitrary 256D array.
A caller can still mislabel its producer; this version check does not
authenticate semantic roles.

## Mechanism

Instead of forcing an arbitrary all-vector low-rank residual onto the
role swap, `learn_block_theta` checks each target block against the
candidate source blocks across independently paired, varying observations.
It learns a unique injective copy assignment (or -1 for a non-copy target
block), with separate source/group/cue-disjoint selection and at least
two declared contexts in each fold. A constant block cannot qualify as
a universal copy. It rejects ambiguous copy assignments and selection
mismatches. No source-to-target mapping is supplied. The immutable
Theta pin includes the schema, operation role, learned copy map and
calibration exclusions.

`BlockMemory` is separate M: for a partial map, the **unused source blocks**
form an exact content-derived context key; current evidence supplies
only the missing output blocks. Missing blocks must agree across all
active observations and held validation. No average is used to suppress
contradictory prototypes. Each context has its own certificate and pin.
A new context requires its own observations/validation, and acquisition/
revocation invalidates exactly that context. Same-source monotone
revision after explicit revocation is accepted, not counted as another
independent group. Full-copy maps have one structural law qualified
on multiple contexts, then can transfer under the same supplied
schema; this is a strong inductive bias, not guaranteed arbitrary
semantic generalization. Every read is inferred, witnessed=None and
execution_permitted=False. In a composition, the intermediate's origin
is recorded as inferred and cannot be acquired as external evidence.
Group labels and origins are externally declared, not authenticated.

## Native sensory results

Controlled templates: handed/note, delivered/parcel, sent/letter and
passed/card. Theta fit and selection use only first two, independent
names. Per operation per seed: Theta fit 16/context, selection 12/context,
M fit 8/context, validation 6/context; 12 held groups for each four
templates. The third and fourth templates and all held name IDs are
unseen by fit; the same authored relative syntax is shared. 650 disjoint
single-BPE opaque lexical identities per seed, 4,886 actual native
token observations, 44,672 real codec events. Both chemistry/cortex
clocks 0→0. No native physical ticks or generation. Source and BPE
hashes in block_native_results.json.

| Experiment | Two seeds, correct / wrong / refused |
|---|---:|
| Learned swap Theta, all four contexts | 96 / 0 / 0 |
| Voice M with context0 only | 24 / 0 / 72 |
| Voice M after independent context1 acquisition | 48 / 0 / 48 |
| Shuffled lexical targets with true M observations, known held extents | 0 / 0 / 48 |
| Two-hop swap→voice, all contexts | 48 / 0 / 48 |

Both seeds learned swap copy assignment [1,0,2,3], including the two
context blocks; voice learned [1,0,-1,-1], i.e. name copies with context
payload to be learned by M. No hardcoded permutation supplied.
All successful predictions are exact to 1e-8 (observed errors zero).
Two-hop intermediate 96/96 bit-identical to independently encoded actual
source text; no hidden intermediate name IDs provided. The remaining
48 final unknown-context requests refuse, instead of the earlier
low-rank model's 47 false admissions on its own new-template panel.
These are different protocol fixtures, not a paired improvement claim
for the exact same query set.

Adding context1 preserves context0's pin, exact output and Theta pin.
In each seed a contradictory actual pair (same source context/names,
wrong target object) withheld the affected context after validation,
while the other context remained bit-identical. Revocation and fresh
validation restored the prior exact prediction. Shuffled lexical targets
learn only the context copy [-1,-1,2,3], not role transfer; support/
validation refuses all held requests even with true later M observations.

## Limits

This result demonstrates relation-copy acquisition conditional on
explicit positional mention slots, and content-sensitive scoped residual
memory. The upstream role/VSA/router still needs to produce that schema
without an oracle, especially in complex syntax with shared ambiguity.
The exact context key is intentionally conservative: perturbations or
unknown context cause refusals; no tolerance window or semantic
paraphrase transfer is certified here. Complete copy law portability
depends on stable block semantics. Partial outputs are context-specific
prototype vectors, not broad knowledge or world-state facts. No persistent
serialization, native chemistry, D1–D7/physical readout, Mesh, public
language generation or end-to-end workflow claim. Stage 5/6 remain gated.

Reproduce:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.hmce.vsa2_residual.block_native_benchmark --root . --assets /path/to/asset_root --seeds 8311 8317
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_residual.test_block_operator
```

Pure NumPy contract tests 3/3 PASS, including schema mismatch, inferred
origin, exact held copy, scoped updates, monotone revision, ambiguity
refusal, conflicting context, source split and tiny context change.
Native benchmark completed both seeds using the same actual unmodified
sensory code and explicit wire schema. Full integrated smoke remains
separate.
