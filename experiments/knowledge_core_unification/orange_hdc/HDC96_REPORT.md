# HDC96 — exact bounded algebraic HDC histogram recovery

Independent GF(64) degree≤2 RS×Hadamard pointer implementation motivated by [Deng & Raviv](https://arxiv.org/abs/2511.01838). Conditional proof differs from general paper list decoder: n>2u+2s, disjoint s+1 triples, exact multiset histogram reconstruction with declared error bound. Universe 262144, benchmark explicit subset50257; table+constants4288 bytes, trace8192 bytes. Same-code finite-field XOR binding and pair overlap≤2 of 64 proven by polynomial degree. Four fixed distinct-load groups and high load30, two seeds, 320 total controlled panels, 256 admitted exact multisets and 64 refused above declared bound. Includes plausible wrong histogram rows preserving count, plus up to2 independently detected parity erasures. No claim that error count is inferable from a valid-looking histogram. Two tests pass after correcting test-only invalid bound expectation (s=15 was actually admissible).

| Distinct pointers | Admitted cases | Median candidate set | Median algebraic ms | Median exhaustive ms | Median paired speedup |
|---:|---:|---:|---:|---:|---:|
|4|64|33|2.01|103.28|50.03×|
|8|64|235|1.79|82.02|30.57×|
|16|64|1513.5|7.31|71.11|12.91×|
|24|48|3153|10.01|126.22|7.22×|
|30|16|1664.5|5.94|79.92|14.36×|

Time includes interpolation/support/reconstruction, separate FWHT hist time in JSON. Parallel load variability retained; Python/NumPy exhaustive same-code scan, not optimized native comparison. Equal 4096-int16 HDC65 Walsh *clean* ranking only (different corruption geometry); true membership 256/256,512/512,1010/1024,1475/1536,1776/1920. Direct pointer record would cost only 24–180 bytes before protection, so no recommendation to replace exact source index. HDC97 explicitly measures same-cell direct redundancy and overlap of corruption masks, not merely bytes. No native linguistic behavior, semantic facts or source authority.
