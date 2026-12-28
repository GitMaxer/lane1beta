# V492 Actual native tensor history exact codec comparison

Actual original durable native owner archives, independently authenticated producer manifest and source input. Rebuild baseline bytes and original SHA exactly; compare equal envelope and metadata. No new native source acquisition during codec collection: all payloads were actually observed earlier, and each variant executes two fresh actual next native clock/drive comparisons per owner across pre/post-morph states. Every archived frame reverse-order decode checked against actual original full native hash. Bounded depth3 previous local tensor slot reference (shape/dtype matched, content-verified, exact XOR residual and zlib), conservative metadata cost admission; compare reference-only vs combined finite codec search. Max depth/work and original payload digest verified. Hash identifies payload not owner. Independent official held-out source V488/V489 and durable V490/V491; fixed codec options chosen before these recordings.

|Width|Format|Policy|Bytes|Savings vs equal baseline|Median encode ms|Median seek ms|Exact frames|Actual next continuations|Codec tags|
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
|64|full|baseline|565,559|0.00%|43.16|1.86|260|40|{'zlib': 618, 'raw': 142}|
|64|full|delta|517,403|8.51%|43.28|1.78|260|40|{'zlib': 578, 'raw': 142, 'xor_ref': 40}|
|64|full|search_delta|513,003|9.29%|63.00|1.54|260|40|{'packbits': 40, 'zlib': 529, 'shuffle': 40, 'raw': 131, 'xor_ref': 20}|
|64|split|baseline|495,627|0.00%|44.67|1.95|260|40|{'zlib': 378, 'raw': 142}|
|64|split|delta|447,511|9.71%|37.93|2.23|260|40|{'zlib': 338, 'raw': 142, 'xor_ref': 40}|
|64|split|search_delta|443,040|10.61%|46.77|2.02|260|40|{'packbits': 40, 'zlib': 289, 'shuffle': 40, 'raw': 131, 'xor_ref': 20}|
|128|full|baseline|871,938|0.00%|48.99|2.27|260|40|{'zlib': 638, 'raw': 122}|
|128|full|delta|780,309|10.51%|55.85|2.30|260|40|{'zlib': 592, 'raw': 122, 'xor_ref': 46}|
|128|full|search_delta|770,340|11.65%|203.05|2.33|260|40|{'packbits': 20, 'zlib': 523, 'xor_shuffle': 20, 'shuffle': 20, 'raw': 131, 'xor_ref': 46}|
|128|split|baseline|723,317|0.00%|48.85|2.90|260|40|{'zlib': 398, 'raw': 122}|
|128|split|delta|632,516|12.55%|47.89|2.95|260|40|{'zlib': 358, 'raw': 122, 'xor_ref': 40}|
|128|split|search_delta|622,561|13.93%|61.98|3.00|260|40|{'packbits': 20, 'zlib': 289, 'xor_shuffle': 20, 'shuffle': 20, 'raw': 131, 'xor_ref': 40}|

[ZipLLM](https://arxiv.org/abs/2505.06252), [Brevis](https://arxiv.org/abs/2608.02162); independent finite transforms, not A* or full external compressor implementation.

[Machine-readable evidence](summary.json). Research-only; no main/default change.
