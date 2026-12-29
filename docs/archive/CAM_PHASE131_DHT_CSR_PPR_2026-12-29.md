# CAM CXXXI — exact ordered CSR native PPR propagation

Experimental closed same-snapshot query list only; no approximate matrix
reduction, live activation, CUDA/G3, or release claim.

CXXX showed repeated original scalar normalization can be eliminated, but
native PPR propagation still dominates and cached Python rows cost ~29.5 MB
at 9600. Compile actual sorted native normalized graph rows to readonly CSR
arrays (int64 offsets/columns, FP64 ratios and dangling mask). Original
native seed dict, damping, number of iterations, episode prune threshold,
concept stage, ranking and chain consumer are unchanged. During recurrence,
enumerate active sources in native sorted order; repeat each source over its
original ordered target rows. Multiply in FP64, then unbuffered
`np.add.at` in original edge order, not a CSR matrix multiply, unordered
reduction, or approximate PPR. Preserve key presence including zero flows,
dangling self retention, dict insertion order and parent first-witness via
first target occurrence. Explicitly bound graph inventory, exclude metadata/
temporal scope, pin original owner and source before/after. An untimed
verify mode reconstructs actual raw score/parent dicts using separate
scalar propagation on the exact compiled rows and checks typed ordered
hashes, including edge counts, before accepting each result.
See [CSR structure](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html)
and [NumPy unbuffered indexed accumulation](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html).
No claim that generic parallel floating reductions are bitwise identical;
exactness is the measured ordered contract here.

Frozen source `a11ec05aa6f7eaf82eff38dc8f04522170d965ac8f3813c8b92f0e4c1b4f8e77`.
Raw uncompressed SHA-256 `63f57bf580d4ef874ce76c962d8974b264e24e5165fb5cea8f286aa3b796469b`.
Two fresh actual native acquisitions (1871 load8,1873 load32,368 actual
acquisition ticks excluding pilots), five separately synthetic-input
native storage scale workloads (1877 loads256/1024/4096/9600,
1879 load9600). Four timed arms: native, CXXX both caches, ordered CSR,
CSR plus compiled candidate scores. 704 distinct query pairs; 5,632
actual timed mode/repeat pairs, plus 704 untimed verify pairs.
1,408 actual raw recurrence checks (episode and concept) passed with
identical ordered full score and parent digests, including 17,502,244
edge visits in the verify replay. 288 random graph cases also checked
(pruned/unpruned, dangling, different damping and iteration counts).
All returned native DHT direct and PPR output dictionaries exact.
No extra native physical ticks; scale is actual storage API on synthetic
inputs, not actual organism training at capacity. Source/acquired core
unchanged.

| load/seed | prior cache complete ratio | CSR-both graph ratio | CSR-both loop ratio | CSR-both complete ratio | prior cache shallow bytes | CSR array bytes |
|---|---:|---:|---:|---:|---:|---:|
|8/1871|1.007×|.390×|.431×|.840×|10,176|1,626|
|32/1873|.788×*|.993×|.906×|.962×|86,376|15,057|
|256/1877|1.346×|.900×|.889×|1.090×|255,032|41,392|
|1024/1877|1.748×|3.285×|2.964×|1.815×|2,207,064|378,896|
|4096/1877|1.679×|3.691×|3.369×|1.808×|12,011,400|2,090,000|
|9600/1877|1.395×|3.296×|2.892×|1.481×|29,539,752|5,173,456|
|9600/1879|1.416×|3.226×|2.885×|1.468×|29,557,456|5,171,024|

Single-thread CPU, paired median ratios; complete includes exact
boundary and arrays compilation; no untimed verify included in speed.
*32 prior cache timing includes one 130 ms outlier. Native small cases
vector CSR overhead is worse; at 256 prior scalar cache remains more
efficient. At 9600 combined CSR loop ~2.89×, complete 1.47–1.48× versus
ordinary native; 3.6–6.2% incremental complete benefit relative to the
prior combined cache. Raw CSR array size ~5.17 MB compared with shallow
Python row bytes ~29.54 MB, not exact RAM saving (other node maps, scratch
and candidate matrix excluded). No whole-model speed claim.

Next inspect the ordered first-target occurrence / source-index scratch:
the sort over every edge can be replaced by exact minimum occurrence
over target positions, with parent-first index preserved. Measure
memory and end-to-end benefit rather than assuming improvement.

Verification: 46 focused, 3,663 curated CPU tests (8 skipped, 15 subtests),
1,006 NightLab passed. Archive raw-witness audit included.
