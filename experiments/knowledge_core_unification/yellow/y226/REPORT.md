# Y226 — compact layout plans, independent panel

**Detached candidate:** three fresh seeds 9907/9923/9931, 18 actual HKB pages, each with independently observed soft/pure content; compare three modes, 54 page decodes, 3,456 facet checks. All final fields agree with original SVD within 9.25e-15, all levels/masks/statuses identical; no label/authority leakage. Three focused tests pass and combined Y224–226 + HKB distributed/integrity suite 26/26. Checksum, stale source, same-layout correction and bounded solver fallback verified.

| Width | Mode | Packed plan bytes over measured pages | Warm aggregate read ms | Fallbacks / pages |
|---|---|---:|---:|---:|
|256|FP64 Y225|1,830,341|18.46|0/12|
|256|FP32 refinement|899,033|28.81|0/12|
|256|FP16 refinement|454,337|35.72|0/12|
|256|matrix-free CG|9,641|432.96|12/12|
|512|FP64 Y225|3,635,746|20.14|0/6|
|512|FP32 refinement|1,782,796|42.06|0/6|
|512|FP16 refinement|895,744|45.53|0/6|
|512|matrix-free CG|8,692|757.81|6/6|

Original generation-checked SVD aggregates 75.36ms and 184.91ms respectively. FP16 plan reduces packed **auxiliary plan** bytes 75.18%/75.36% versus Y225, with 4–5 FP64 residual correction steps; stock SVD to FP16 warm read speed 2.11×/4.06×. FP32 uses 2 corrections and ~50.9% fewer plan bytes. Current M/Atlas/evidence ledger backing remains unchanged, and the plans remain larger than their distributed signal payloads. Compiling, checking and materializing the factors costs time; see raw timings. FP64 plan is fastest warm; FP16 is a memory/latency tradeoff, not universal superiority.

**Negative result:** all CG candidates stopped with small iterative residual but failed the independent stricter estimate/physical-residual condition, so all 18 returned the original SVD result. 129–168 iterations; this is neither a useful fast nor a verified factor-free path. Do not select it. No fabricated exactness claim: successful mixed-precision candidates meet a conservative numerical estimate and independent empirical comparisons; no proof for arbitrary ill-conditioned inputs. No native activation. [Raw results](results.json), [protocol](PLAN.md).
