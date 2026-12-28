# V51 — local attractor margin write gate vs matched random suppression

02:15–02:16 UTC; extends [Storkey basins of
attraction](https://www.research.ed.ac.uk/en/publications/the-basins-of-attraction-of-a-new-hopfield-learning-rule/)
and V46–47. Local gate: decay old W, calculate
m=min_i x_i(Wx)_i for current observed native bipolar code;
if m>=.25, suppress only candidate Storkey update (retain physical
decay). No stored pattern list, future label or extra learned state.
All arms still call actual native ca3_store, then candidate shadow
matrices overwrite/reconstruct only isolated autoassociation
channel. Suppression not an actual native compute saving.

8 native streams of128 actual localized native EC ticks
(4 seeds×repeat/drift), four receiver arms: native capacity decay,
Storkey slow decay, margin gate same decay, random gate with
same number of suppressions per seed. Random schedule frozen from
adaptive count then shuffled (not an online algorithm).
Actual native DG and CA3 pre-completion observation. Repeated
EC stimuli yield only14–16 unique CA3 codes/128, drifting
stream62–66. 1024 source native ticks,4096 actual native writer
calls,96 actual batched native retrieval calls. 257 suppressed
candidate increments on repeated vs49 on drift, same random dose.
Exact code recall after128 writes, n512 per condition:
| regime | flip bits | native | full Storkey slow | margin gate | matched random |
|---|---:|---:|---:|---:|---:|
|repeat|0|32|512|360|224|
|repeat|8|32|486|292|143|
|repeat|16|29|92|188|111|
|drift|0|13|77|99|71|
|drift|8|10|17|32|32|
|drift|16|6|4|9|13|

Gate outperforms matched random mainly repeated regime, but
full slow Storkey has much better exact/8-bit recall. At
16 flips gate beats full slow on repeats; drift8 ties random
and drift16 worse random. No global dominance; identical CA3
codes conflate identities, not language or episodic accuracy.
One focused test, explicit repeat/decay/sham; no default activation.
