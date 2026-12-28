# V.102: exact native vocabulary-bound sparse index archive at full BPE scale

Primary conceptual source [Deep Compression](https://arxiv.org/abs/1510.00149), exact existing shared weights rather than quantization. V89 portable dictionary stored full ordered vocabulary and map; V99 full50,257 archive399,462 B dominated by repeated index metadata, actual dictionary payload only8256 B. V102 stores exact existing vocabulary digest and live coordinate digest (requires recipient's independently available exact ordered full vocabulary), most common column ID plus sparse exceptional positions, or dense map if shorter. Canonical bounded binary envelope, externally attested byte digest and native weight digest, all original columns restored, no pickle, tamper/vocabulary reorder refused. **Not standalone vocabulary storage**: exact live ordered IDs must already exist; do not compare whole model/tokenizer size to projector archive.

Actual fresh native material owner seed1451 (known mechanism), public registered GPT-2 BPE candidates4096 and full50,257. Independent native captures6 each,168 physical teacher acquisition ticks. Actual native blocked ridge solve, bit-exact decoded W after archive. Untrained4096 negative control, all4096 columns distinct, no savings. Full untrained archive not attempted (unnecessary memory/negative control duplication).

| Native actual matrix | Unique cols | Sparse archive bytes | Portable archive | Dense W bytes | Dense/sparse |
|---|---:|---:|---:|---:|---:|
| Untrained4096 |4096|8,473,884|8,493,149|8,454,144|<1× |
| Trained4096 |4|8,661|36,080|8,454,144|~976.1× |
| Trained50,257 |4|8,662|399,462|103,730,448|~11,975× |

Only three actual taught target columns plus common absent column; full support not guaranteed to compress. The ~8.7KB archive reconstructs the exact **sparse-support 103.7MB native output matrix**, not the whole neural network, tokenizer, original receipts or sufficient-statistics history. Output W still allocated for native decode. Each scale8 real native free rollouts,106 physical free ticks;4/4 paired full raw rows equal per scale, each1/4 exact and2/4 first correct. 16 free rollouts,212 physical free ticks. No language improvement, full-vocabulary learning, live activation or energy claim. This is actual full registered vocabulary competition with small trained support.

Reproduce: python tools/probes/deep_research_v_sparse_index_archive.py --assets /tmp/lane-public-gpt2 --output-dir reports/research/sparse_index_archive_v102 --sizes 4096 50257. Unit tests test_research_projector_sparse_index_archive.py 2 passed.
