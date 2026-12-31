# P92 (M09/M17/M18) — hierarchical directed relation identity and complete sparse/bitmap path proposals

## Scope and mechanism

P85 demonstrated that a quadratic all-pairs directed HDC catalog can recover more valid paths than an unordered bag, but may falsely imply uniqueness at top-K and is much less practical than an exact sparse graph. P92 implements a new factorized candidate representation: exact hierarchical key `(world, context axes, trajectory, relation, ordered role pair)`, two local supports per observed edge at `(direction, exact outer identity)`. The middle is an exact world-local ID of `(source class, literal identity)`. A same-literal person and place remain different; world/context/trajectory and relation direction/roles never merge. The fixture explicitly supplies the role-invariant identity bridge at a shared middle; this is **not** discovered coreference, parsing, learned semantics or a new direct fact. Source-only facts are UNBOUND_FACT_TRACE, execution=false. Exact current native EdgeIndex/PilotScope/ReadLease governs every edge, not its index representation. No native response, answer/logit/trace/W/SLL, Flat/neuron tick or live grant. The common Wave12 at 68afe63 independently transfers P65 and addresses width/termination/HMCE, not this route; exact native sources unchanged from common f8f9b59 and pinned in run.py.

Three actual families compared on identical current edges: sorted packed uint32 supports (sparse), Python exact hash sets (hash), adaptive exact sparse/bitmaps (hybrid), and conservative sparse binary fingerprint OR bundles (hfilter D64/256, deliberate collision D8 and all-shared D1). Hybrid selects a dense exact bitset only when ceil(local vocabulary/8) is smaller than the same support's 4 bytes/member; exact intersection yields all candidate middles, including ambiguity. When both supports are dense, bitwise AND avoids explicit per-middle checks. HDC-inspired filter uses three distinct deterministic hashed bits per exact local middle, OR bundle per support. With an actual shared middle its bits must appear in both bundles; zero overlap proves no shared middle, and a candidate missing any of its own bits in the other bundle cannot match. A nonzero intersection or full mask never proves membership. Every candidate passes exact membership. All-same-bit stress control retains full exact result despite worst collisions. This is a conservative Bloom-style algebra, not learned VSA or an inference target. No approximate top-K or score-based uniqueness.

First pass found repeated flat JSON metadata dominates, so a documented post-first-pass refinement groups all bucket keys under one canonical worldview/context/trajectory/relation/ordered-role prefix. Group packet stores 10-byte fixed headers (direction, dense flag, local outer ID, count), derived payload extents and optional fixed signature bytes. All arms use exactly the same group metadata format. Original repeated-flat-format packet measured on identical supports as a size control; held topology was already examined at that refinement, so do not claim independent blinded format selection. Detached packets include SHA256, external expected packet digest, canonical restore, exact two-direction edge reconstruction, exact signature recomputation; no packet establishes native fact authority. Immutable issued index has frozen support objects, immutable packed bytes/bitsets/hash sets, mapping proxies and sealed attributes. Snapshot creates index itself from the complete native current-edge scan, refuses unissued/incomplete/foreign/old/restored candidates even if its own matching reads would yield no answer. The monotonic native Registry epoch, actual owner digest, EdgeIndex counts and exact row sidecar identity guard before/after scan and each guarded query; under the pinned append/revoke-only APIs, new observations (even without epoch change), declaration ambiguity, source revocation and scope closure invalidate. Model is an experimental same-thread/quiescent scope, not a hostile mutable Python process, transactional live runtime or incremental cache deployment.

## Actual source and independent oracle

Two disjoint literal cohorts (seeds149/211), distinct graph topologies/degrees (3 roots/12 mids and 4 roots/16 mids); actual official GPT2 BPE source bytes/order/sites, native encoder SDR + fixed projection for controlled source anchor, actual isolated CPU CA3 source-only writer, actual current same-lease edge read. Distinct role names per relation (ORIGIN/DESTINATION, SUPPLIER/RECEIVER, OWNER/ASSIGNEE). 47 actual native anchor rows and 124 native source observations; same anchor identity reuses exact role/class row, separate literal spans/receipt witnesses remain separate. Controlled graph includes repeat testimony, positive/negative/refuted/unknown/conflicting facts, functional conflict/release, reverse valid path, ordered relation reversal, same endpoints with multiple middles, same literal under different classes/worlds/context/trajectory, independently enrolled but initially unobserved source and no-source/forged query. Native owner bank digest exact through read/refresh. Direct current testimony scan with explicit negative/functional conflict rules, independent of Hierarchical and native private edge buckets, yields exact edge oracle. Cross-product of oracle edge pairs with exact ordered semantics defines complete path set, not candidate ranking.

Initial, new observation (same Registry epoch) and partner revocation snapshots tested. Revoking one of two legitimate observation copies leaves exact current fact intact; later revoking the last partner removes the path. Explicitly deferred place-route has no path before actual native observation and gains one after. Functional competing-slot revocation releases lawful alternate route; no phantom route through already revoked feed. Native scope closed at end. All observed FactViews remain source-only, UNBOUND_FACT_TRACE, execution=false. 4,290 actual native decisions across observation scans, guard reads and adversarial receipts; owner unchanged. A query is independently enrolled exact literal source/roles/classes/context/trajectory and ordered relation declaration; no answer token or hidden target supplied. Every returned middle must have two current native observed source receipts in the exact requested order. Actual registry identity and same-lease receipt check copies. Snapshot-level completeness relies on full current generation scan, not per-candidate mere presence.

| Scope | Queries | Positive | Ambiguous | Complete path tuples | No current path |
|---|---:|---:|---:|---:|---:|
| Primary (3 snapshots) | 105 | 38 | 20 | 83 | 67 |
| Different held topology (3 snapshots) | 120 | 50 | 34 | 179 | 70 |
| Total (repeated snapshots, not 225 independent source tasks) | 225 | 88 | 54 | 262 | 137 |

All seven approaches: 225/225 exact full path sets including every ambiguous case, 1,575/1,575 real guarded source queries, identical detached restored packet results. 42 refusals across snapshots (unenrolled source, copied query receipt, wrong world, changed relation order, same-name forged role, restored detached packet and incomplete candidate index), 6 stale-generation refusals, 2 old-index-under-fresh-generation, 2 closed scope, 2 actual forged native row receipt refusals. *Role/class/world/context/trajectory-blind ablation* (non-authoritative direct scan) has false extra middle names in 82/225 queries, 128 extra names; hierarchy is required to preserve exact identity distinction. No inferred edge insertion or fact/trace permission.

## Measured candidate and byte costs

Native 225 query cases (same exact complete set):

| Arm | Explicit exact membership checks | Signature membership checks | Signature-disjoint bucket joins | Signature false positive member checks | Exact bitmap joins |
|---|---:|---:|---:|---:|---:|
| Sparse / hash | 561 | 0 | 0 | 0 | 0 |
| Hybrid exact | 114 | 0 | 0 | 0 | 123 |
| HDC-OR64 | 360 | 437 | 10 | 0 | 0 |
| HDC-OR256 | 360 | 422 | 17 | 0 | 0 |
| HDC-OR8 | 519 | 453 | 0 | 159 | 0 |
| All-same-bit1 | 561 | 453 | 0 | 201 | 0 |

Counts represent candidate membership probes, not CPU instruction count. Hybrid avoids 447 individual probes in 123 exact bitmap intersections; no approximate omission. HDC filters 201 potential exact probes, but adds 422–437 fingerprint operations; not a measured improvement over exact sparse.

| Native graph snapshot | P85-style E²×64 B lower-bound only | Flat sparse packet | Grouped sparse | Grouped hybrid | Grouped HDC64 | Grouped HDC256 |
|---|---:|---:|---:|---:|---:|---:|
| Primary initial, E39 | 97,344 | 4,947 | 1,938 | 1,747 | 2,284 | 3,317 |
| Primary observed, E40 | 102,400 | 5,046 | 1,956 | 1,760 | 2,310 | 3,367 |
| Primary revoked, E40 | 102,400 | 5,221 | 2,046 | 1,856 | 2,416 | 3,521 |
| Held initial, E67 | 287,296 | 6,207 | 2,388 | 2,052 | 2,814 | 4,087 |
| Held observed, E68 | 295,936 | 6,306 | 2,406 | 2,066 | 2,840 | 4,137 |
| Held revoked, E68 | 295,936 | 6,481 | 2,496 | 2,164 | 2,946 | 4,291 |

Grouped metadata alone is roughly 60–62% smaller than repeated-flat sparse packet. Hybrid further reduces grouped packet by ~9–14% and support payload by ~59–63%; P85 quadratic vector-only lower bound is ~55–143 times larger than grouped hybrid here. The P85 comparison is a formula, not a timed native all-pairs benchmark; P85 additionally had labels/codebook. Real sparse baseline already avoids quadratic storage. Hash support has same canonical packed wire payload as sparse, but maintains resident set. Pack includes all metadata, exact local-ID maps, support headers/payload, signature bytes, framing/checksum. Resident Python approximation separately counts object graph headers/keys/buffers once, not allocator RSS or runtime code. Both modes also need identical native evidence, owner tensors and row sidecar: canonical shared evidence serialization estimate 88–119k, owner tensor payload 186–228k, row vectors5–7k; no claim that combination is a real whole-Ziwago checkpoint. Including those identical common costs, grouped hybrid index vs grouped sparse saves only ~0.07–0.10%; do not promote as organism memory reduction.

CPU timing (one sample benchmark.json, seven warm repetitions, Python/Torch machine reported): native cold source/owner+observation construction ~362–487 ms; full current edge refresh ~146–324 ms. Grouped index cold build includes before/after native guard, ~0.5–1.6 ms for sparse/hybrid and about0.8–2 ms HDC, exact detached restore ~0.5–1.7 ms. Median warm detached candidate query primary/held ~1.8–3.3 µs hybrid, ~2.4–4.4 µs sparse, ~1.8–3.2 µs exact hash, ~6–13 µs HDC64/256. Full current-query native checks (actual lease/row/edge, source BPE, owner generation) average ~5–15 ms; shared validation dominates and timing noise exceeds small representation savings. No end-to-end speedup claim. Immutable whole snapshot rebuilt after source mutation; no certified incremental dynamic update cost. Rebuild/refusal included, not hidden stale cache.

Detached scalability panel (not native authority or training, 256 direct queries per size, distinct deterministic graph with sparse tails and dense hubs):

| Middle vocabulary | Edges | Exact path tuples | Grouped sparse B | Grouped hybrid B | HDC64 B | HDC256 B | Warm sparse / hash / hybrid µs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 |324|430|5,958|4,842|7,208|10,953|4.66 / 2.63 / 2.74|
| 256 |1,282|1,676|20,885|16,765|25,207|38,168|11.36 / 3.55 / 3.93|
| 1,024 |5,101|6,676|80,647|63,939|97,257|147,082|47.59 / 7.39 / 9.22|

All 768 detached query sets exact per arm, packet restore parity. At largest density, hybrid ~20.7% smaller grouped packet, exact hash ~20% faster warm candidate but resident estimate1.64MB vs hybrid0.96MB. HDC64 saturates: 17,449 exact checks vs 17,756 stock, 10,773 collisions; D256 still 12,337 exact checks and5,661 collisions. Warm HDC230–309µs (run sample varies), larger byte cost, hash exact remains stronger. This is a **NO-GO** for the conservative HDC auxiliary filter here; no false-negative protection matters only because exact fallback is always retained. Exact hierarchical grouped/adaptive bitset is a useful candidate donor where local support density justifies it, but not a new learned phenomenon or native runtime activation. Need prospective actual whole-organism observed fact/trajectory authority, comparably current state and source scope before deployment. No default, no learned W replacement, and no authority from geometric or packet identity.

## Reproduce

From repository root with exact pinned runtime and official GPT2 assets, CPU PyTorch2.6.0 and NumPy:

    E=experiments/knowledge_core_unification
    P58="$E/purple_hdvsa_occurrence_registration_v58"
    P92="$E/purple_hdvsa_hierarchical_path_v92"
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/$E/pole_writer:$PWD/$E/pole_witness:$PWD/$E/pole_reader:$PWD/$E/relation_edge_index:$PWD/$P58" python "$P92/run.py" "$P58" /path/to/data/gpt2 --out /tmp/p92.json --bench /tmp/p92-bench.json
    cmp /tmp/p92.json "$P92/results.json"
    (cd "$P92" && PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_index.py)

Separate 7 mechanical tests cover role/world/class/trajectory separation, ambiguity, all-shared collision, dense/sparse grouped metadata, immutable supports, externally coherently rehashed corrupt signature/count refusal, empty/duplicate, five independent random topology scans. Qualification deterministic, benchmark separate and not byte-reproducible timing.
