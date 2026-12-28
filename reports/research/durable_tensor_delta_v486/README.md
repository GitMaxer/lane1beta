# V486 Actual native tensor history exact codec comparison

Actual original durable native owner archives, independently authenticated producer manifest and source input. Rebuild baseline bytes and original SHA exactly; compare equal envelope and metadata. No new native source acquisition during codec collection: all payloads were actually observed earlier, and each variant executes two fresh actual next native clock/drive comparisons per owner across pre/post-morph states. Every archived frame reverse-order decode checked against actual original full native hash. Bounded depth3 previous local tensor slot reference (shape/dtype matched, content-verified, exact XOR residual and zlib), conservative metadata cost admission; compare reference-only vs combined finite codec search. Max depth/work and original payload digest verified. Hash identifies payload not owner. 

|Width|Format|Policy|Bytes|Savings vs equal baseline|Median encode ms|Median seek ms|Exact frames|Actual next continuations|Codec tags|
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
|64|full|baseline|454,110|0.00%|40.49|1.87|208|32|{'zlib': 484, 'raw': 124}|
|64|full|delta|415,578|8.49%|46.57|1.77|208|32|{'zlib': 452, 'raw': 124, 'xor_ref': 32}|
|64|full|search_delta|412,050|9.26%|61.78|1.80|208|32|{'packbits': 32, 'zlib': 413, 'shuffle': 32, 'raw': 115, 'xor_ref': 16}|
|64|split|baseline|395,375|0.00%|35.76|1.99|208|32|{'zlib': 292, 'raw': 124}|
|64|split|delta|356,863|9.74%|37.27|2.06|208|32|{'zlib': 260, 'raw': 124, 'xor_ref': 32}|
|64|split|search_delta|353,305|10.64%|48.96|2.23|208|32|{'packbits': 32, 'zlib': 221, 'shuffle': 32, 'raw': 115, 'xor_ref': 16}|
|128|full|baseline|701,206|0.00%|49.28|2.18|208|32|{'zlib': 500, 'raw': 108}|
|128|full|delta|628,465|10.37%|52.87|2.18|208|32|{'zlib': 467, 'raw': 108, 'xor_ref': 33}|
|128|full|search_delta|620,507|11.51%|185.01|2.05|208|32|{'packbits': 16, 'zlib': 412, 'xor_shuffle': 16, 'shuffle': 16, 'raw': 115, 'xor_ref': 33}|
|128|split|baseline|579,004|0.00%|43.27|2.83|208|32|{'zlib': 308, 'raw': 108}|
|128|split|delta|506,350|12.55%|47.78|2.97|208|32|{'zlib': 276, 'raw': 108, 'xor_ref': 32}|
|128|split|search_delta|498,395|13.92%|60.57|2.89|208|32|{'packbits': 16, 'zlib': 221, 'xor_shuffle': 16, 'shuffle': 16, 'raw': 115, 'xor_ref': 32}|

[ZipLLM](https://arxiv.org/abs/2505.06252), [Brevis](https://arxiv.org/abs/2608.02162); independent finite transforms, not A* or full external compressor implementation.

[Machine-readable evidence](summary.json). Research-only; no main/default change.
