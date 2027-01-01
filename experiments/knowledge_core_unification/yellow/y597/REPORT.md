# Y597 — prequential native endogenous route propensity (diagnostic positive)

Fixed Y591 actual source-free stock regime, CAL28541/28543 (4096 actual
prior/current route labels), retrospective HELD28547 (2048). No physical
computations added. Fixed six unordered native top2 pairs. Candidate
uses only actual previous effective inputs (stored previous load/Ca),
pre ATP/ADO, prior actual activity EMA1/4/16 and previous pair; fixed
pair bias and online Gibbs/log-linear update AFTER actual label, never
future/current labels in scores. No source identity, answer or route
actuation. CAL-selected eta .3/T1 by mean independent prequential CAL
NLL. Locked prior to reading HELD, exact CAL seal
`e3a01b7d8603682dae703ba43ed7121f2dc7bf4160237517b472732a6a5d4497`,
train/init weights remain local, no weight artifact published.

| Retrospective HELD 2048 | NLL (lower better) | Brier | Pair top1 |
|---|---:|---:|---:|
| Uniform |1.791759|.833333|129|
| Empirical CAL+online |1.657961|.792382|545|
| Markov CAL+online |.707775|.319922|1646|
| Frozen CAL Gibbs |.998960|.356342|1648|
| Adaptive Gibbs |.665548|.289230|1670|

Adaptive positive strict diagnostic potential: NLL −5.97% vs strongest
baseline Markov, Brier −9.59%, top1 +24/2048, adaptive vs frozen NLL
−33.38%. Both predeclared 1024 halves improve (first .820301→.766966;
second .595250→.564130), no after-HELD tuning. This is a genuine
prequential learning signal on **one retrospective held organism in
one fixed source-free stock regime**, not a fresh prospective result,
not routing action learning and not native current authority. Correct
route support only predicted, not current spike/Mesh/branch. Even a
high-probability pair must still have actual current router/shadow and
qualification. No energy or wall speed claim. Candidate could rank
hypotheses; test separately on fixed fresh owners without changing CAL
lock/hyperparameters. Default-off. All raw observations and coeff bytes
local, compact score/hash only.
