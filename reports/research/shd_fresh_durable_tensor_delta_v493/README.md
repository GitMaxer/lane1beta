# V493 Actual native tensor history exact codec comparison

Actual original durable native owner archives, independently authenticated producer manifest and source input. Rebuild baseline bytes and original SHA exactly; compare equal envelope and metadata. No new native source acquisition during codec collection: all payloads were actually observed earlier, and each variant executes two fresh actual next native clock/drive comparisons per owner across pre/post-morph states. Every archived frame reverse-order decode checked against actual original full native hash. Bounded depth3 previous local tensor slot reference (shape/dtype matched, content-verified, exact XOR residual and zlib), conservative metadata cost admission; compare reference-only vs combined finite codec search. Max depth/work and original payload digest verified. Hash identifies payload not owner. Independent official held-out source V488/V489 and durable V490/V491; fixed codec options chosen before these recordings.

|Width|Format|Policy|Bytes|Savings vs equal baseline|Median encode ms|Median seek ms|Exact frames|Actual next continuations|Codec tags|
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
|64|full|baseline|793,556|0.00%|73.75|1.87|380|40|{'zlib': 638, 'raw': 362}|
|64|full|delta|738,527|6.93%|77.65|1.83|380|40|{'zlib': 559, 'raw': 362, 'xor_ref': 79}|
|64|full|search_delta|733,399|7.58%|100.81|1.90|380|40|{'packbits': 40, 'zlib': 516, 'shuffle': 213, 'raw': 172, 'xor_ref': 59}|
|64|split|baseline|639,645|0.00%|62.24|2.30|380|40|{'zlib': 278, 'raw': 362}|
|64|split|delta|591,538|7.52%|67.51|2.22|380|40|{'zlib': 238, 'raw': 362, 'xor_ref': 40}|
|64|split|search_delta|586,413|8.32%|73.30|2.29|380|40|{'packbits': 40, 'zlib': 195, 'shuffle': 213, 'raw': 172, 'xor_ref': 20}|
|128|full|baseline|1,215,692|0.00%|72.08|2.01|380|40|{'zlib': 658, 'raw': 342}|
|128|full|delta|1,110,567|8.65%|85.95|2.13|380|40|{'zlib': 570, 'raw': 342, 'xor_ref': 88}|
|128|full|search_delta|1,099,941|9.52%|123.77|2.02|380|40|{'packbits': 20, 'zlib': 507, 'xor_shuffle': 20, 'shuffle': 193, 'raw': 172, 'xor_ref': 88}|
|128|split|baseline|926,581|0.00%|65.24|2.57|380|40|{'zlib': 298, 'raw': 342}|
|128|split|delta|835,813|9.80%|65.40|2.51|380|40|{'zlib': 258, 'raw': 342, 'xor_ref': 40}|
|128|split|search_delta|825,217|10.94%|74.22|2.55|380|40|{'packbits': 20, 'zlib': 195, 'xor_shuffle': 20, 'shuffle': 193, 'raw': 172, 'xor_ref': 40}|

[ZipLLM](https://arxiv.org/abs/2505.06252), [Brevis](https://arxiv.org/abs/2608.02162); independent finite transforms, not A* or full external compressor implementation.

[Machine-readable evidence](summary.json). Research-only; no main/default change.
