# V484 Actual native tensor history exact codec comparison

Actual original durable native owner archives, independently authenticated producer manifest and source input. Rebuild baseline bytes and original SHA exactly; compare equal envelope and metadata. No new native source acquisition during codec collection: all payloads were actually observed earlier, and each variant executes two fresh actual next native clock/drive comparisons per owner across pre/post-morph states. Every archived frame reverse-order decode checked against actual original full native hash. Finite raw/zlib, byte-plane shuffle, adjacent-byte XOR shuffle, bool bitpack candidate search; explicit decoder and bounds, no arbitrary code or lossy float. Marginal storage benefit and increased encoding cost; not a default.

|Width|Format|Policy|Bytes|Savings vs equal baseline|Median encode ms|Median seek ms|Exact frames|Actual next continuations|Codec tags|
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
|64|full|baseline|633,645|0.00%|59.01|1.40|304|32|{'zlib': 512, 'raw': 288}|
|64|full|search|626,984|1.05%|70.98|1.41|304|32|{'packbits': 32, 'zlib': 461, 'shuffle': 171, 'raw': 136}|
|64|split|baseline|511,530|0.00%|54.76|1.82|304|32|{'zlib': 224, 'raw': 288}|
|64|split|search|504,846|1.31%|66.08|1.86|304|32|{'packbits': 32, 'zlib': 173, 'shuffle': 171, 'raw': 136}|
|128|full|baseline|971,004|0.00%|76.44|2.11|304|32|{'zlib': 528, 'raw': 272}|
|128|full|search|960,116|1.12%|122.81|2.22|304|32|{'packbits': 32, 'zlib': 461, 'xor_shuffle': 16, 'shuffle': 155, 'raw': 136}|
|128|split|baseline|739,554|0.00%|79.71|3.01|304|32|{'zlib': 240, 'raw': 272}|
|128|split|search|728,702|1.47%|89.17|2.53|304|32|{'packbits': 32, 'zlib': 173, 'xor_shuffle': 16, 'shuffle': 155, 'raw': 136}|

[ZipLLM](https://arxiv.org/abs/2505.06252), [Brevis](https://arxiv.org/abs/2608.02162); independent finite transforms, not A* or full external compressor implementation.

[Machine-readable evidence](summary.json). Research-only; no main/default change.
