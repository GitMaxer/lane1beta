# A78 | Stateless phase atlas and observed empty-band rejection

A74 instantiated a 107,519 × 256 complex64 entity codebook. A78 makes
the codebook a deterministic coordinate function of (seed, entity ID,
absolute coordinate), preserving width prefixes and random access without
a persistent dense table. Integer mixing followed by FP64 trig and
complex64 storage is an experimental reproducibility contract on this
runtime, not a cryptographic guarantee or a substitute for source pins.

Three independent seeds, same actual OEWN 2025 source, 48 observed
present relation queries and their actual complete-relation deletions per
seed (fixed tombstone band). A relative global complex noise dose of .35
is shared; the empty band receives noise from the remaining chart.
No observed count is used to stop cleanup: full candidate pool, analytic
independent-phase null threshold 5.4002, cap 16 (explicit fixed budget).

| C width | Present hits / 723 | false present | exact whole present / 144 | exact empty / 144 |
|---:|---:|---:|---:|---:|
|64|4|0|4|144|
|256|158|0|98|144|
|512|275|1|118|143|

This is observed retrieval, not acquisition of unknown meaning. At 512,
one false output remains after actual complete relation deletion.
Geometric confidence alone is not source authorization; the exact
observed CSR comparator verifies all 144 present and 144 absent requests.

Eager vs lazy use identical 2,048-candidate blocks and row reduction,
with top-16 state only. All 864 queries × 16 results (13,824 IDs and
scores each) are bitwise identical, and all width-prefix coordinate
checks pass. At 512, materialized codebook is 220,198,912 B; generated
complex block is 4,194,304 B (52.5× smaller logical candidate payload).
Generator temporaries, score workspace and all other system overhead
are extra; this is not measured peak RSS. Median seconds for eager
construction / eager scan / lazy scan at 512: 1.037 / 1.041 / 1.922.
The lazy route reduces resident canonical point payload but is slower
than a warm eager scan (1.85×); cold build+scan is approximately tied.

Exact packed observed CSR reference: 234,810 directed edges,
107,520 uint32 offsets, uint16 relation and uint32 target -> 1,838,940 B
excluding names/provenance/overhead. Measured construction median .231 s,
144 checks per category across seeds; per seed mixed 96 checks median
.000386 s (including small Python verification overhead). This is an
observed-fact comparator, not a proposed replacement for continuous C.
Its advantage on known discrete facts limits the claims for C.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_lazy_typed_atlas --xml /path/to/english-wordnet-2025.xml.gz.
Source https://en-word.net/static/english-wordnet-2025.xml.gz
(CC BY 4.0 + WordNet license, pinned SHA-256).
