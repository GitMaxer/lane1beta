# V57 — row-local residual delta on actual native CA3 pair writer

02:28–02:29 UTC. [Schlag et al. ICML21](https://proceedings.mlr.press/v139/schlag21a.html),
[Gated DeltaNet](https://arxiv.org/abs/2412.06464),
[Google Titans](https://research.google/pubs/titans-learning-to-memorize-at-test-time-2/)
motivate key/value residual correction. Not those architectures
or pretrained weights. For native bipolar x,v and zero diagonal
W, ΔW_ij=eta(v_i-W_i x)x_j/(N-1) for j≠i; native box [-1,1].
Eta1 exact current-key projection absent clipping; eta.25 or
decay .98 matched alternatives. Same N² persistent matrix.
Actual native pair writer baseline reconstructed exactly every
write; candidate overwrites association matrix only, target
autoassociation identical across arms; reset sequence per pair.
8 actual native local source streams,24 cue/target pairs twice,
then revise8 toward different actually observed target twice.
Synthetic EC observations from native DG/CA3, 1152 source
physical local ticks,2048 actual native pair calls (1536 candidate
writes),800 actual direct native ca3_retrieve calls including
novel. No whole organism language, no invented real-world fact.

Native exact recall (96 target identities per regime/checkpoint):
| regime | writes | flip bits | native Hebb | delta full | delta quarter | delta decay |
|---|---:|---:|---:|---:|---:|---:|
|independent|24|0|3|26|4|22|
|correlated|24|0|4|31|2|29|
|independent|48|0|2|40|7|30|
|correlated|48|0|4|43|8|32|
|independent|64|8|1|20|11|19|
|correlated|64|8|0|17|9|17|

At64/8-flip, revised new exact17/31 and16/31 delta full
vs native0/31 both; protected exact only2/64 and1/64.
Direct MSE falls8.48→.53 and9.91→.60 but native mean bit
accuracy falls .765→.756 and.763→.738. Native codes collide:
70/96 and62/96 unique-by-code keys at final. Exact memory
false recognition on truly distinct unstored key code:
native0/40 and0/41, delta full10/40 and13/41.
Thus revision gain is real but protection and false recognition
fail. Two focused tests. No default activation. Next V58
uncertainty/covariance directional correction, test stability,
matched scalar/low-state comparisons.
