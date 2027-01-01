# HDC225 — exact parity subspace isolation in a shared full-competition readout

One shared 256×3N W, no separate head or forced answer. Same paired clustered source-style observations, two declared operators (identity-invariant vs oriented identity); train A then B in actual sequential simulated multiclass local margin updates, matched ordering, norm and required margin; supplied operation type (not target) selects fixed code. Actual initialized native basis22201 (same exact HDC222 basis SHA) and independent Gaussian control. 8 conditions each, 4608 held examples per task aggregated.

| Native basis code / learning | A before B | A after B | retained prior correct | B after B |
|---|---:|---:|---:|---:|
| Untyped mixed |3335/4608|4/4608|2/3335|3299/4608|
| Typed operation MAP |3335/4608|3320/4608|3244/3335|3180/4608|
| MAP + TRAIN-A orthogonal update guard |3335/4608|3335/4608|3335/3335|2485/4608|
| Disjoint parity route |3888/4608|3888/4608|3888/3888|2727/4608|

Gaussian repeats the qualitative conclusion: parity route A3848→3848/4608, B2652/4608; ordinary typed MAP A3256→3185/4608, B3119. Both controls lose B acquisition when enforcing protection. Parity route beats TRAIN-A projected guard on B (native2727 vs2485) while preserving more A (3888 vs3335), but is worse than nonprotected MAP on B (2727 vs3180). The two-code design thus trades acquisition vs protection; **not a universally superior decoder**. MAP guard train rank191, held max drift ~1.75e−15 native / 5.32e−15 Gaussian: held happened to be within the protected span in this synthetic case, but was not selected for protection. Disjoint route uses zero opposite parity coordinates, so all A held full-score tensors and corresponding W rows are SHA-exact over B learning on every 8 native and 8 Gaussian conditions, max drift0. This is constructive exact protection at fixed features and verified operator route, not proof of long-term stability under real physiological drift. Untyped no-operation comparison catastrophically forgets A as expected.
The underlying group Z2 maps an oriented representation by diag(−I,I), invariant subspaces are orthogonal; relevant [group-equivariant representation paper](https://proceedings.mlr.press/v48/cohenc16.html), [group-invariant random features](https://arxiv.org/abs/1506.02544). Source operation in this synthetic task is declared, not understood by an autonomous organism.

Next: recover the directed acquisition deficit without compromising exact A, compare private source bank with same shared storage + explicitly measured added delta; independently stress asymmetric parity budgets and frozen even residual read. Do not equate exact synthetic retention with native physical retention. HDC223 native factorial still independent and pending. [Raw evidence](HDC225_RESULTS.json), [preregistration](HDC225_PREREG.md), 2 component tests pass.
