# HDC17 — batched exact source-verified peeling

72 panels, clean and independently perturbed detached MAP/SBC counters, four fresh seeds ×3 loads ×3 code geometries ×2 noise settings. Pure bounded score arithmetic batched by 64 keys, same per-round source commitments, tie rule, residual and output. All 72 `peel_batch` complete reports (verified sets, remaining rounds, residual nonzero counts) exactly equal existing `peel`; no wrong verified. One lifecycle test compares 64 full score vectors, three chunk sizes, revision/retraction and shards for two backends. Noise on sparse counters is a strong synthetic stress and may produce negative signed residuals (not a valid persisted native counter).

| M | encoding | scalar/batch CPU aggregate | median scalar→batch ms |
|---:|---|---:|---:|
|128|MAP1024|1.14×|61.97→52.74|
|128|SBC16×64|1.22×|83.47→73.22|
|128|SBC32×64|1.06×|85.50→74.11|
|512|MAP1024|1.22×|416.15→346.48|
|512|SBC16×64|1.44×|483.78→354.18|
|512|SBC32×64|1.19×|419.43→345.12|
|1024|MAP1024|1.31×|652.88→548.95|
|1024|SBC16×64|1.38×|890.60→721.72|
|1024|SBC32×64|1.16×|1014.61→872.78|

Batch logical scratch estimates ≈0.295/1.11/2.16 MB respectively, not RSS. Verification/authority cost remains. No capacity gain from this exact optimization alone; HDC18 tests negative-proof scheduling to address overload.
