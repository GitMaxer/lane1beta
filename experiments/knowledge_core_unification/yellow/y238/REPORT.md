# Y238 — current Wave15B affine memory: fast witnessed batch

**Detached candidate.** Three fresh seeds 11119/11131/11149, real Wave15B `AffineMemory` on 48 source-qualified states, all 3 explicit modes × 256/512D × 1/8/64 requests = 54 panels, 1,314 ordered requests, 815 unique current witness checks; stock and exact-SVD batch agree exactly, Gram plan max value delta 7.83e-15, identical status/levels/masks, zero fallback. 2/2 focused tests compare true tangent Gram and validate independent current factual witness, stale correction and rehashed in-span forged signal (with valid geometric solution) refused. No Atlas value used to solve; independent verification only.

| Width/mode | Warm single key vs original | 64-query batch vs original | 64-query plan vs same exact-SVD batch |
|---|---:|---:|---:|
|256 redundant|2.16×|21.97×|1.77×|
|256 balanced|2.63×|23.52×|1.72×|
|256 dense|2.05×|30.89×|1.72×|
|512 redundant|3.10×|77.92×|2.90×|
|512 balanced|2.95×|81.90×|2.73×|
|512 dense|3.12×|89.25×|2.52×|

Aggregate matched time ratios across three seeds, same source/witness integrity costs. Large batch ratios reuse block solves and repeated witnessed checks, not whole-organism acceleration. Auxiliary plan bytes average 48–64KB (256) / 104–116KB (512) vs actual signal payload 6–8KB; use for repeated workload, not automatic memory benefit. Timing on single-thread CPU may include concurrent detached workload; no strict hardware speed guarantee. No erasure claim (Y240 separate), mode/owner/authority unchanged. [Raw panels](results.json), [protocol](PLAN.md).
