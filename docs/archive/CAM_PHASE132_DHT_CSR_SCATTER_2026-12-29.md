# CAM CXXXII — exact first-occurrence CSR scatter

Research-only alternative strategy on the CXXXI closed native CSR scope.
Default original sort strategy and native path unchanged. No live policy,
concurrent mutation, G3, CUDA, or release claim.

The earlier exact CSR recurrence finds first target by sorting/unique
of the full traversed edge list and materializes repeated per-edge
source/offset vectors. For each sorted actual source row preserve its
ordered CSR edge addresses using one repeated row-offset correction
plus edge positions. Compute one native FP64 alpha*source per source
then repeat; the edge multiplication and ordered unbuffered add remain
identical. Compute first witness via integer `minimum.at` over target
positions, sort only the distinct first positions, recover actual source
row by searching cumulative counts. Thus parent and insertion order,
zero/dangling mass, prune threshold, original native normalized rows and
edge traversal remain exact. [NumPy unbuffered indexed operations](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html)
motivate explicit add/minimum accumulations; no unordered floating
aggregator or approximate reduction is substituted.

Frozen source `2c80a0c62ed7cafcc73e098043db7d6d1873d00560f9933d9274534b147978ba`.
Raw uncompressed SHA-256 `99ce5a1492e01099072ada27f3ae4c7f2b09c4698f62efe0da43676b2d8ae99b`.
Two fresh actual native acquisitions (1891 and1897 at load8/32, 394
physical acquisition ticks excluding pilots), five separately synthetic
inputs through native DHT storage (1901 load256/1024/4096/9600,
1907 load9600). 704 distinct direct/PPR query pairs, 4,224 actual timed
pairs across native, prior CSR-both, new scatter-both, two alternated
repetitions. Additional 1,408 untimed query pairs across two independent
scalar-reference checking strategies. Exactly 1,408 matching raw
episode/concept witness hashes in **each** verify strategy (2,816 checks),
17,085,127 edge visits per verify strategy. Every ordered raw score and
first-witness parent digest matches both original CSR strategy and native
scalar reference. All native returned direct/PPR result dictionaries
and complete owner unchanged. 288 random graph tests of the new strategy
also match old CSR and scalar.

| load/seed | incremental propagation ratio | incremental query-loop ratio | incremental complete ratio | new complete vs native |
|---|---:|---:|---:|---:|
|8/1891|1.114×|1.071×|1.032×|.845×|
|32/1897|1.248×|1.097×|1.585×*|.937×|
|256/1901|1.146×|1.082×|.964×|.925×|
|1024/1901|1.765×|1.389×|1.136×|2.034×|
|4096/1901|1.756×|1.367×|1.088×|1.963×|
|9600/1901|1.549×|1.206×|1.015×|1.512×|
|9600/1907|1.683×|1.317×|1.110×|1.591×|

Paired medians from alternating single-thread CPU runs. Full closure
includes the exact streamed boundary pin and compilation. Scalar verify
outside timing. *One old CSR complete measurement at small 32 was
145.9 ms vs the other 69.6 ms; not robust. At 9600 current raw propagation
~398–433 ms vs 642–699 ms; complete ~4.0–4.1 s. The remaining closure
limits the total incremental win. Small banks should retain the original
scalar path.

Scratch Python allocation peak (compiled graph excluded, one actual
native seed-derived representative query, same exact recurrence):
- 1024 episode: 859,009→600,445 bytes (−30.1%).
- 9600 episode: 3,618,917→2,976,591 (−17.75%); 3,079,695→2,203,813 (−28.44%).
- 9600 concept: ~367,800→~481,100 bytes (+30.8%); fixed dense first-occurrence
  array is a cost for a small active concept frontier.
This is allocation peak, not RSS/VRAM or a whole-query peak. No claim
of universal speed or memory reduction for all graphs.

Decision: keep explicit exact option, promising for high-load closed
retrieval; continue on quality of source/knowledge acquisition and
retrieval rather than micro-optimizing this pathway further.

Verification: 44 focused, 3,681 curated CPU tests (8 skipped, 15 subtests),
1,006 NightLab passed. Archive raw-witness audit included.
