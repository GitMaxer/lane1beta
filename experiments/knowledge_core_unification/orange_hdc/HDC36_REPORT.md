# HDC36 — exact compact bipolar rank-one tensor candidate

New integer version of HDC35 rotation-only. All traces 8192 B (4096 int16 counters). Book is bit-packed independent code components; a candidate tensor is their outer product. Full candidate contraction, no inferred source authorization. Exact dense int64 oracle agreement on 72 query panels across shapes/seeds; integer correction and retraction, refused stale proof and overflow leave original counters unchanged. Complete 48 independently seeded panels ×32 queries ×3=4608 decisions, no incorrect released pointer.

| Load | Vocab | Depth | Full MAP | Rank2 | Rank3 |
|---:|---:|---:|---:|---:|---:|
|64|128|4|128|128|128|
|256|16|2|122|124|127|
|256|128|2|117|115|122|
|256|128|4|116|113|119|
|1024|16|4|72|74|79|
|1024|128|2|32|38|37|
|1024|128|4|33|34|39|

Counts /128. At V16: packed full MAP book 8192 B, rank2 256 B (32× smaller), rank3 96 B (85.3× smaller); V128 65536/2048/768 bytes. This is **book-only** compression, not the trace, registry, Python overhead or whole organism. At equal trace budget rank3 matches or exceeds full baseline on most reported high-load conditions but all fail many queries. Mean query ms across panels 2.616 full, .612 rank2, .821 rank3; full reference unpacks every 4096D candidate then permutes, an inefficient baseline, so no claimed speed gain vs optimized packed MAP. Mean write ms .230/.210/.301. HDC37 will transport the query trace back into the fixed book coordinate once, compare exact optimized packed full MAP and tensor lookup on large vocabulary with all logits, no runtime source change. This is a particularly promising *synthetic* exact knowledge component; live DHT or speech integration requires independently measured native causal evidence and source lifecycle guarantees.
