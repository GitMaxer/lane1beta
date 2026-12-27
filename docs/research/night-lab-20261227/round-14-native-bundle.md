# R14 — v2 whole-native handoff: detached manifest ownership, noop and owner independence

Base `dc442fcebc97d23aa29ef7a722ead54165440213`, actual tiny CPU Flat
owners (seed19/73, 3×128), no G3/GPU/checkpoint/official trainer/main changes.
Existing V2 bundle remains a staged delta over one exact paused original,
not a new portable installer. No relaxation of physical identity or
per-slot manifest checks, no new learning rule.

## A. Mutable manifest evidence is not independently owned — score15

Actual native export returns detached weights and geometry, but
`make_native_bundle` returned `original=export["original"]` by reference,
each manifest borrowed the same `binding_slice`, and supplied norm corridor
metadata passed through without defensive copy. Actual baseline:
- changing returned candidate topology from3 to99 **mutates the source
  export**, invalidates previously pinned source export digest;
- editing one slot's binding slice mutates siblings and original export;
- modifying originally supplied nested tensor/list corridor after packaging
  changes an already-hashed manifest/bundle;
- editing a derived ablation's corridor mutates the full original candidate
  and caller-owned corridor. Source provenance can no longer be trusted as
  an immutable record even though native owner is untouched. Hash
  verification normally detects the tamper; this is ownership/availability,
  not a bypass granting permission to stage arbitrary weights.

Candidate uses the existing data-only owned-evidence copier for original
metadata, individual per-slot binding slice and corridor values, including
detached tensor clone and nested mapping/list/tuple copy. No dtype/shape/
value/schema/normalization change; each manifest is separately owned.
Four baseline regression tests fail for these four actual seams, candidate
passes. Actual changed normalized projector staged and teacher-forced
native observations fully restore raw source state. The original source
export, caller metadata and unaffected slot receipts remain untouched.

## B. A vocabulary no-op must not write the owner — score13

Actual `extend_native_vocabulary(core,[already_registered],authorized=True)`
performed a full before-image transaction and copied the existing
projector over itself. The raw logical SHA stayed exactly equal but actual
PyTorch projector version incremented +1 per no-op. This changes live
owner version/receipt identity and costs a snapshot/backup/copy. Candidate
checks authorization/quiescence/token IDs as before, verifies existing
canonical mapping and shape, computes the exact preserved-column SHA
without writing; checks actual clock, owner identity and version before
return. Nonempty append remains in existing transaction and still
preserves the original column bytes.

Two exact real owners, eight alternating paired calls each; old version
deltas all+1, new all0, all output receipts and whole runtime raw hashes
match. Same isolated no-op entrypoint wall medians 16.677→.875ms (seed19)
and12.588→.271ms (seed73); process CPU16.678→.866ms and12.589→.268ms.
This is the genuine *redundant already-registered* path in tiny 3×128
owners, not real vocabulary growth or full-organism acceleration.
No claim of T4/G3 gain, shared CPU timing noisy. Actual newly registered
tokens[2,3] from initial[0,1,31], old vs new receipt/whole native state
identical and no physical tick, old columns exact. Nonempty append
functionality preserved.

## C. Cross-slot owner storage alias is not captured by value digest — score15

Two actual cortical FF tensors in different slots can be distinct Python
Tensor objects with overlapping backing bytes. Existing inventory checks
only object IDs; actual hostile fixture can export the overlap. In second
actual control, start with independent equal-byte arrays and valid export,
substitute an equal-byte aliased view into different slot, retaining the
complete raw runtime SHA. Baseline stages the purported exact receiver
because logical value digest is not a storage-alias manifest. No source
weights were legitimately installed in this controlled test. Validate
disjoint mutable owner storage ranges before exporting or staging,
while preserving legitimate disjoint views of a common backing allocation.
Use the shared metadata-only single-module helper (no tensor scans), not
a global digest schema change. Ambiguous strided intersection rejected
as unproven, not assumed overlap. Separate direct full-native and
single-module controls. Actual prior export accepted aliased owner, and
actual prior stage entered the context after equal-byte alias substitution;
new full flat inventory guard rejects both before assignment with no source
mutation. Actual disjoint shared-allocation views remain legal and export
bytes unchanged.

## D. Typed source identity is not interchangeable numerical metadata — score15

Actual source export with rehashed numeric aliases seed19.0 (was int19),
physical_tick=False (was int0), runtime_version19.0 (was int19) passed old
v2 canonical validation and entered stage despite typed anchor declaration
changed. The actual live typed raw state was still distinct in its literal
metadata; Python equality of dict values had treated it equal. Also actual
malformed owner seed=True or tokenizer_sha256="unbound" exported despite
absent canonical identity. Candidate validates v2 anchor shape, seed and
tick/version exact integer type, canonical digest spelling, original
topology/binding structure, and compares actual/source/bundle anchor by
typed `data_sha256` rather than Python numeric equality. These are source
identity preflight checks, not a change to native source hashing. All five
actual baseline defects reproduced, candidate rejects before stage. Mixed
per-slot rehashed rule/mode is still rejected in both versions, explicitly
tested as a version boundary.

[Actual A/B receipts](round-14-native-bundle-ownership-evidence.json) use
exact prior make/append methods extracted from pinned git source on
the same recipient and runtime version. Normal old/new canonical bundle
SHA identical **within same runtime source**, both stage and true append
native output/whole-state receipts exactly equal. A new source hash after
code changes is intended. New tests exercise raw no-op version change,
negative-zero nested evidence ownership, independent sibling and source
buffers, normal actual stage+rollback, real append and disjoint/aliased
storage fixtures. Final dedicated **16/16** candidate vs exact base **4/16**
(12 concrete failures), prior focused42/42 before additional storage/type
cases. Initial invalid positive control used width32 with a 128-cell SLL;
corrected fixture to actual 3×128 and reran exact baseline; no false bug
count. No claim of source-attestation security: a hash pins
bytes, not a teacher's truth, and mutable package data must still be
verified at every stage.

Caller-supplied norm corridors remain **assertions**, not measured live
assimilation. Current V2 package accepts one global rule & refinement mode
per bundle, requiring all native zones/Mesh/decoder. Different per-slot
learning methods need a new explicitly versioned contract and real
compatibility gates; do not pretend heterogeneous rules work by calling
a shared mode. Stage remains only; new skill/sensory/CA3/chemistry live
adapters not installed. User's goal of x-small assimilation requires
qualified actual native all-zone corridor, held-out content, retention,
and ongoing learning evidence, not merely canonical metadata.
