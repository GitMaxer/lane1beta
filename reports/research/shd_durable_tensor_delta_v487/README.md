# V487 Actual native tensor history exact codec comparison

Actual original durable native owner archives, independently authenticated producer manifest and source input. Rebuild baseline bytes and original SHA exactly; compare equal envelope and metadata. No new native source acquisition during codec collection: all payloads were actually observed earlier, and each variant executes two fresh actual next native clock/drive comparisons per owner across pre/post-morph states. Every archived frame reverse-order decode checked against actual original full native hash. Bounded depth3 previous local tensor slot reference (shape/dtype matched, content-verified, exact XOR residual and zlib), conservative metadata cost admission; compare reference-only vs combined finite codec search. Max depth/work and original payload digest verified. Hash identifies payload not owner. 

|Width|Format|Policy|Bytes|Savings vs equal baseline|Median encode ms|Median seek ms|Exact frames|Actual next continuations|Codec tags|
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
|64|full|baseline|633,645|0.00%|70.87|1.87|304|32|{'zlib': 512, 'raw': 288}|
|64|full|delta|589,649|6.94%|77.39|1.70|304|32|{'zlib': 448, 'raw': 288, 'xor_ref': 64}|
|64|full|search_delta|585,535|7.59%|90.89|1.81|304|32|{'packbits': 32, 'zlib': 413, 'shuffle': 171, 'raw': 136, 'xor_ref': 48}|
|64|split|baseline|511,530|0.00%|63.89|2.44|304|32|{'zlib': 224, 'raw': 288}|
|64|split|delta|473,032|7.53%|64.93|2.33|304|32|{'zlib': 192, 'raw': 288, 'xor_ref': 32}|
|64|split|search_delta|468,914|8.33%|75.49|2.46|304|32|{'packbits': 32, 'zlib': 157, 'shuffle': 171, 'raw': 136, 'xor_ref': 16}|
|128|full|baseline|971,004|0.00%|79.00|2.25|304|32|{'zlib': 528, 'raw': 272}|
|128|full|delta|886,614|8.69%|88.02|2.24|304|32|{'zlib': 455, 'raw': 272, 'xor_ref': 73}|
|128|full|search_delta|878,088|9.57%|120.65|2.19|304|32|{'packbits': 16, 'zlib': 404, 'xor_shuffle': 16, 'shuffle': 155, 'raw': 136, 'xor_ref': 73}|
|128|split|baseline|739,554|0.00%|69.95|2.85|304|32|{'zlib': 240, 'raw': 272}|
|128|split|delta|666,932|9.82%|72.05|2.62|304|32|{'zlib': 208, 'raw': 272, 'xor_ref': 32}|
|128|split|search_delta|658,407|10.97%|78.76|2.81|304|32|{'packbits': 16, 'zlib': 157, 'xor_shuffle': 16, 'shuffle': 155, 'raw': 136, 'xor_ref': 32}|

[ZipLLM](https://arxiv.org/abs/2505.06252), [Brevis](https://arxiv.org/abs/2608.02162); independent finite transforms, not A* or full external compressor implementation.

[Machine-readable evidence](summary.json). Research-only; no main/default change.
