# Output-only exact source proof explanation compression

## Format and exact reconstruction

The codec is an optional representation of source batch explanation outputs,
not a new HKB store, proof cache, source table cache, or authority. It does
not serialize the common strict nested proof base. Its header pins the
explicit typed query, owner, current generation/context/scope, caller complete
catalog and selected law/selection identities. Only actually referenced
observation and Law declarations are represented in common provenance tables:
full actual EdgeRef source, role/endpoint, context/version/scope, positive
observation status and functional typing; full selected Law key, ordered
path/head, observed guard, sources and fit-version pairs. Structural sharing
uses exact tuple equality over these provenance identities, claimed relation,
ordered child nodes and actual guard reference, not a hash as proof.

Three deterministic compact UTF-8 JSON representations:
1. `full`: per-request local source DAG and candidate records. Already shares
   exact referenced observation/Law provenance dictionaries, rather than
   repeating full base or redundant record metadata.
2. `nodes`: exact global structural witness node interning, per-request local
   node ID maps (including original noncontiguous IDs and ordered children).
   If a valid request contains two structurally equal local nodes with
   different IDs, explicit local child overrides preserve exact reconstruction.
3. `shared`: also interns exact candidate descriptors (head receipt and status,
   structural root, leaf and selected fit group tuples) and source-group tuples.
   Per-request root local ID recovered from the exact mapping; ambiguous roots
   retain the explicit original local ID.

All request IDs, explicit exclusions/pairwise settings, requested/actual
operator modes, statuses/reasons, work metadata, candidate head receipt/group,
root ID and source inventories, unobserved values, ordered local witness DAGs,
and prior failed/deferred requests reconstruct exactly. The decoder rejects
wire byte/work/output caps, malformed references, duplicate IDs/dictionary
entries, forward child links, root/claim mismatch, ambiguous maps without
override, unreferenced dictionaries and inconsistent batch status; it returns
no partial reconstruction. The encoded proof explanation is not qualification.

## External current qualification

`verify_source_explanations_current` takes the decoded explanation, the
caller's complete expected ordered request tuple and the actual current HKB
Map/catalog binding. It **recomputes** the strict current unfiltered catalog
proof; the wire base/header/digest alone never authorizes a result. It matches
each entire wire EdgeRef and actual selected Law declaration to the new exact
current proof, including source/version/role/path order/fit pins. Every
successful reconstructed request gets fresh independent closed exclusion
tables for all candidate positive/negative diagnostics, then independent
current witness replay. Explicit prior failed requests remain unqualified,
not negative deductions. Final exact current owner/Map/context/scope/catalog
and selected law pin check gates acceptance; no stale receipt or actual conflict
qualifies. No persistent cross-query explanation authority or HKB writes.

## Reproduction and tests

Actual external pinned HKB Ultimate core a262b357b, SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.

```sh
GOA_HKB_ULTIMATE_CORE=/path/to/core.py python -m unittest goa_yellow.test_source_explanation_codec
python -m goa_yellow.benchmark_source_explanation_codec --hkb-core /path/to/core.py --json source_explanation_codec_metrics.json
```

Eight actual dedicated tests: deterministic exact all three mode reconstruction
and equal external proof; valid duplicate structural local witness subtree/root
IDs independently verify after exact ambiguity override; partial failed
original requests preserved; forged actual source/version/law fit/scope,
candidate omission/negative, request intent, invalid local/global maps and
unreferenced dictionaries; exact encode/decode/external work boundaries,
wire byte caps, truncated wire; actual stale Map refusal.

28 fresh actual HKB Maps,112 same-call explanation payloads (1/4/8/16 requests),
336/336 exact original reconstruction across three formats and 336/336
independent current successful-subset qualification, zero wrong acceptance.
812 original request outcomes,808 originally source-qualified preserved
(4 actual previous refusals retained),20,120 candidate records and3,599 actual
original witness nodes. 672 exact decoder byte/work-cap refusals;112 omitted
candidate receipts rejected;192 actual wire source/selected-law provenance
tamper cases rejected,112 wrong-version wires refused,28 newly stale Map
receipts rejected.

## Actual bytes, strong controls and work

Each wire is compact canonical JSON with shared exact current provenance and
no common full proof base (all formats identical scope). The strongest control
chooses, *per payload*, the smaller of compact full per-request DAG and exact
node-only global structural sharing. The enhanced shared-candidate format
is compared both raw UTF-8 bytes and deterministic lossless zlib level9 bytes
of each exact wire; zlib is a transport-size diagnostic with verified
round-trip, not a claimed runtime acceleration or a new wire decoder.

| Requests | Strongest control raw bytes (sum) | Enhanced raw bytes | Strongest control zlib bytes | Enhanced zlib bytes |
|---:|---:|---:|---:|---:|
|1|257,094|224,554|25,869|27,625|
|4|414,380|318,833|35,011|38,867|
|8|673,475|373,176|46,913|44,436|
|16|1,151,829|476,164|62,809|50,554|
|All112|2,496,778|1,392,727|170,602|161,482|

Raw total reduction **44.2%**, wins98/112; 16-request total reduction58.7%,
median per-payload ratio0.644. Enhanced zlib total reduction5.35%, substantially
smaller than raw because generic compression already exploits repetition;
only27/112 compressed payload wins, overall median ratio1.019 (**slightly
worse**), single/four request zlib totals worsen, 16-request zlib total
reduction19.5% and median ratio0.994. Do not equate aggregate byte savings with
typical compressed payload size. A raw structural codec is a useful optional
format, especially large repeated explanation batches, not always the smallest
compressed transport.

Median 16-request counts: original local witness nodes65 vs12.5 global
structural nodes, candidate records128 vs29 exact shared descriptors.
Logical work measured separately from bytes:
- All payloads median encode work full568.5, nodes706, enhanced907;
  median decode full588, nodes619.5, enhanced571.5.
- 16 requests median encode full1,215, nodes1,849, enhanced2,785;
  decode full1,460, nodes1,442.5, enhanced1,190.5.
- External independent current verification work **identical** across all
  modes (median6,601 all payloads;19,709.5 at16 requests). Compression does
  not improve epistemic work or change source proof/negative completeness.

Keep optional output-only representation. Full compact per-request wire
or ordinary compressed wire may be better on small batches. No persistent
HKB or verified support authority, no native/physical efficacy assertion.
