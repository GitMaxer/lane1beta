# HDC209 — exact compressed phase snapshots vs credit history

Actual HDC195 independently recovered compact source+A/B1/B3 overlays. Canonical independently pinned XOR-byteplane-zlib snapshots, bit exact all three phase overlay values and original full W streamed SHA. One component test includes signed zero, evicted/restored columns, wrong source, truncated/trailing frames; no-overwrite file publication shared with HDC193.

| Historical format (additional to same 4,350,115B palette) | Archive bytes | Paired encode s | Restore s |
|---|---:|---:|---:|
|Full mathematical teacher ledger|149,520|previous|19.56 (paired here)|
|Three independent phase frames|839,792|4.42|4.27|
|Incremental phase chain|360,500|4.00|4.27|

Incremental changed columns103→79→21 between A/B1/B3, vs independent103/181/183. Chain 2.33× smaller than separately stored phase frames, 2.41× larger than mathematical ledger; paired snapshot restore4.58× faster than full replay when palette already loaded. Palette load12.97s in same concurrent run, total combined archive4,710,615B and cold time ~17.24s vs paired full replay32.54s (not comparable to earlier 10.82s run). Snapshot does not preserve teacher history; archive size is not equal-coverage compression. No full W allocation during compact replay/restore, no physical runtime state or current source authority.
