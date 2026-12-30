# HDC04 — count-superposition SBC with native modular binding

Primary mechanism: [Frady et al., Variable Binding for Sparse Distributed Representations](https://arxiv.org/abs/2009.06734). In Lane 1 the existing `SBCVSAShardedHippocampus` already implements modular block binding; this candidate adds versioned count superposition and source-verified peeling, not a replacement hippocampus.

Four independent seeds × four loads × four configurations (64 panels, 7,680 pointer observations). All 20 unit tests passed, including direct equality of 64 random modular pairs against the actual native binding and unbinding methods.

| M | MAP1024 direct | SBC16×64 direct | SBC32×32 direct | SBC32×64 direct | Verified peel (all configurations) |
|---:|---:|---:|---:|---:|---:|
|32|128/128|128/128|126/128|128/128|128/128|
|64|233/256|224/256|227/256|254/256|256/256|
|128|296/512|274/512|263/512|451/512|512/512|
|256|312/1024|261/1024|261/1024|562/1024|1024/1024|

At the same expanded D=1024, SBC uses half the accumulator bytes (2,048 vs 4,096) and a 2,048/4,096-byte pointer codebook instead of 131,072 bytes plus 524,288-byte float cache. At equal accumulator bytes SBC32×64 uses 2× expanded D, 4,096-byte codebook and outperforms MAP1024 direct cleanup at load 128/256. Hard block WTA is very lossy, e.g. SBC16×64 only 43/1024 correct at load 256. Peeling uses the exact source commitment, so the perfect synthetic recovery is **not** unsupervised inference; duplicate candidate codes, invalid revision, wrong receipt, overflow and retractions fail closed. No wrong verified pointers in these panels.

At M=256, median direct query CPU wall time MAP .124 s, SBC16 .102 s, SBC32×32 .109 s, SBC32×64 .117 s; peeling .111/.130/.170/.124 s respectively. No general speed advantage established. Logical array bytes exclude Python allocator/RSS and authority JSON; full write still copies the shard transactionally. No measured hardware power or native language improvement. The next step is to examine HDC retrieval in the existing native DHT, not substitute a separate synthetic fact dictionary.
