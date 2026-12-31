# Y304 — preserve the old chart, ascend nested dimensions only when needed at strict numerical tolerance

Y302/Y303 rank4 fails at strict 2e−6 physical linear-read tolerance. Instead acquire a **nested** fit-only orthogonal residual ladder with fixed ranks 4,8,12,16,24 (stop if evidence cannot support rank; no invented directions). Initial base2+innovation2 chart from Y297 remains a bitwise-identical prefix; extra directions use exactly the same observed source-disjoint early/late fit records, not held states. For an already observed state, evaluate conservative checked row envelopes, choose the smallest chart with error bound ≤2e−6, else exact full FP64 read. This is a fixed representation precision rule, not auto-acquisition, learned future prediction or physiological activation. Preserve the two original coordinate coefficients bitwise. Prepare once, reuse immutable numeric groups with exact observation retained for fallback.

Actual Y280 archived owners 21911/21913, 608 observed target rows and 155,648 reference projected coordinates:

| Owner | Certified rows / exact fallback | Rank histogram among certified | Max error vs FP64 direct | Max difference vs recorded native odd projection |
|---|---:|---|---:|---:|
| 21911 | 294/10 | 173×12,121×16 | 5.87e−7 | 9.44e−7 |
| 21913 | 274/30 | 18×4,1×8,216×12,39×16 | 5.10e−7 | 8.69e−7 |

100 alternating repeated-read benchmark runs per owner:

| Owner | Dense | Fixed rank24 checked row | Nested ladder | Dense speed ratio |
|---|---:|---:|---:|---:|
| 21911 | .401ms | .135ms | .0955ms | **4.20×** |
| 21913 | .407ms | .154ms | .122ms | **3.33×** |

Preparation is more expensive: 9.70 / 6.40 ms for ladder vs 2.31 / 1.64 ms fixed rank24, so amortized benefit requires repeated reads (~32 / 23 versus dense in this run). Prepared numerical bytes 353,120 / 347,392 vs fixed rank24 372,096 and original raw 311,296, excluding shared chart/operator matrices and object overhead. No claim of compression of raw data or single-read speedup. Fixed rank24 admits the same rows; ladder reduces work while retaining accuracy within the requested tolerance. Zero tolerance uses dense exact. All 1,216 original base-coordinate values preserved bitwise, independent direct read verifies every output. The numerical guarantee is checked for observed states and FP64 computation, not a rigorous interval arithmetic proof, not bitwise native FP32 equivalence. Source/role/generation authority must remain with current HKB archive and chart; no automatic native hook. [Receipt](results.json).
