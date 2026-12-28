# V483 Actual native tensor history exact codec comparison

Actual original durable native owner archives, independently authenticated producer manifest and source input. Rebuild baseline bytes and original SHA exactly; compare equal envelope and metadata. No new native source acquisition during codec collection: all payloads were actually observed earlier, and each variant executes two fresh actual next native clock/drive comparisons per owner across pre/post-morph states. Every archived frame reverse-order decode checked against actual original full native hash. Finite raw/zlib, byte-plane shuffle, adjacent-byte XOR shuffle, bool bitpack candidate search; explicit decoder and bounds, no arbitrary code or lossy float. Marginal storage benefit and increased encoding cost; not a default.

|Width|Format|Policy|Bytes|Savings vs equal baseline|Median encode ms|Median seek ms|Exact frames|Actual next continuations|Codec tags|
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
|64|full|baseline|454,110|0.00%|37.37|1.43|208|32|{'zlib': 484, 'raw': 124}|
|64|full|search|448,029|1.34%|47.70|1.49|208|32|{'packbits': 32, 'zlib': 429, 'shuffle': 32, 'raw': 115}|
|64|split|baseline|395,375|0.00%|34.20|1.81|208|32|{'zlib': 292, 'raw': 124}|
|64|split|search|389,280|1.54%|41.35|1.86|208|32|{'packbits': 32, 'zlib': 237, 'shuffle': 32, 'raw': 115}|
|128|full|baseline|701,206|0.00%|50.91|2.07|208|32|{'zlib': 500, 'raw': 108}|
|128|full|search|690,921|1.47%|78.62|2.24|208|32|{'packbits': 32, 'zlib': 429, 'xor_shuffle': 16, 'shuffle': 16, 'raw': 115}|
|128|split|baseline|579,004|0.00%|48.71|3.05|208|32|{'zlib': 308, 'raw': 108}|
|128|split|search|568,696|1.78%|59.66|2.87|208|32|{'packbits': 32, 'zlib': 237, 'xor_shuffle': 16, 'shuffle': 16, 'raw': 115}|

[ZipLLM](https://arxiv.org/abs/2505.06252), [Brevis](https://arxiv.org/abs/2608.02162); independent finite transforms, not A* or full external compressor implementation.

[Machine-readable evidence](summary.json). Research-only; no main/default change.
