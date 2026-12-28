# V426 actual lossless original teacher retention archive

Actual native source-owned teacher ledger with original weighted positive and negative captures. Encode exact FP32/64 bits (including signed zero) per capture using bitmap+nonzero words only when smaller, otherwise dense. Exact source archive SHA, decoded budget, ledger and full W verification; subsequent actual append and negative retraction performed on restored sparse ledger. Real source rows largely dense, structural header overhead can lose. Independent zlib baseline shown. No float quantization or inferred labels.

|Stage|Original dense archive bytes|Sparse format bytes|Zlib dense bytes|Zlib sparse bytes|
|---|---:|---:|---:|---:|
|1|39692|40410|33685|33779|
|2|79064|80500|61152|61297|
|retract_negative|76861|78246|59414|59558|

[Lossless compression for incremental tensor snapshots](https://arxiv.org/abs/2505.09810). Independent Lane format, no reproduction of external benchmark.

Machine-readable [summary](summary.json), [raw native receipts](raw.json). Research-only; no main/default change or execution permission.
