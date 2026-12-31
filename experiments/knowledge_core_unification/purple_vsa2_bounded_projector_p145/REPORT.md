# P145 — Norm-bounded RMSProp: physical acquisition NO-GO

Native Flat and real trainer, six arms, 1950 physical ticks. Exact native EMA preview, actual per-step scaling, frozen representation and Mesh updates; no logits/answer modification. 2 unit tests passed.

| Seed | Arm | Actual W norm sum | Max ratio to SGD bound | Median scale | Old trained before→after | New train | Held |
|---|---|---:|---:|---:|---:|---:|---:|
|10481|bounded|11.39253|0.9999909405433608|0.012631767410992227|0→0|0/8|0/8|
|10487|bounded|11.47168|0.9999860327840923|0.01358180636064725|0→0|0/8|0/8|
|10561|bounded|10.47647|0.9999962913680974|0.013183961197237252|0→0|0/8|0/8|
|10561|sgd|10.47405|n/a|n/a|0→0|0/8|0/8|
|10567|bounded|11.83271|1.0000022917837794|0.012622442942941133|1→0|0/8|0/8|
|10567|sgd|10.45481|n/a|n/a|0→0|0/8|0/8|

All six fail old-acquisition and new-acquisition gates. Bounded RMS credit norm is now comparable to SGD (~10.5–11.8 sum); max measured applied ratio 1.0000023 (rounding tolerance), raw intended step bound enforced. Yet no new correct free answer in any arm; the one initially correct old answer and old held answer on 10567 bounded are lost. Adaptive direction alone is not sufficient. P142 large norm was not a safe solution either. This points to phase/feature credit and actual spiking availability, not simply optimizer gain. No default.
