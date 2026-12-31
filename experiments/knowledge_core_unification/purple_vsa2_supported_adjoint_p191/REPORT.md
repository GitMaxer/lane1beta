# P191 — Supported role-product and scene adjoint parity: PASS

Fresh actual input owners, 256 physical ticks including basis fitting, actual role-product/scene architecture. Role contrast fitted on independent observed active/passive afferents, scene prior traced from actual onset, fixed arithmetic-probe gate. Correct population normalization for existing supported architectures; preserved native unsupported guard.

| Seed | Architecture | Onset? | Max stock feature error | Max corrected | Max stock gradient absolute error | Max corrected |
|---|---|---|---:|---:|---:|---:|
|10961|role-product|True|0|0|1.39698e-09|1.39698e-09|
|10961|role-product|False|0.785585|7.45058e-08|1.98791|1.49012e-07|
|10961|scene-continuity|True|0|0|1.39698e-09|1.39698e-09|
|10961|scene-continuity|False|0.785585|7.45058e-08|1.98791|1.49012e-07|
|10967|role-product|True|0|0|6.98492e-10|6.98492e-10|
|10967|role-product|False|0.592901|7.26432e-08|2.44|1.49012e-07|
|10967|scene-continuity|True|0|0|6.98492e-10|6.98492e-10|
|10967|scene-continuity|False|0.592901|7.26432e-08|2.44|1.49012e-07|

Both gates pass, 16 eventful windows. Role-product onset already normalized, near-zero local derivative compared absolute tolerance; continuation and scene continuation had same mismatch as native default. Corrected max forward ≤7.46e−8 and local gradient abs≤1.50e−7. This supports a minimal reviewable patch for already-supported architecture paths only, no added unsupported source-clock code. P194 patch artifact; actual full training P190 separate. No runtime/default activation.
