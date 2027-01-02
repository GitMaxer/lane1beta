# CA3 Fix #44: actual native B content/EOS credit and step-magnitude sham
Source a352312e, same seed1877 balanced consistent native A/B protocol. [Preregistration](../../credit-preregistration.md), [native prediction observer](../../credit_observer.py). Four complete CPU arms, each 48 free, 480 physical training ticks, A8/8 before B, exact group owner restore. All four initial/preB32 actual native raw rows exactly match prior same-base controls; passive stock and prior-best projected+freeze reproduce all48 actual historical raw and every W/bank/credit/physical training receipt. All guards exit0. 
## Direction versus magnitude
Sham B-only leaves native gradient direction intact, scale native W gain by would-be projected residual/full-feature norm from **each own live event**; prior A basis same. This is a norm-scale matched sham, not transplanted event tape or exactly equal realized arm budget. 
|Arm|Actual W applied norm sum (B)|Protected raw score subspace L2 drift|A retained /8|B acquired /8|
|---|---:|---:|---:|---:|
|stock|6.3150|2.6460|2|0|
|sham|3.1441|1.3103|2|0|
|sham + freeze scope|3.1914|1.3320|2|0|
|project + freeze scope|3.3752|7.4220e-6|**6**|0|

Prior matched projection-only achieved5/8 at norm3.3113; freeze-only1/8 norm6.3596 (see [previous factorial](../current-base-balanced)). Actual sham norms close but not exactly equal projected arms, and physical trajectories differ. This is stronger evidence directional protection matters beyond simply halving W gain on this fixture; no successful B or joint gate.

## Actual pre-learn native predictions and detached same-read post-write scores
Every B arm had 24 declared training positions: 12 content, 12 EOS, each 10 genuine eventful prediction/credit receipts and 2 eventless. No imputed rank for silence. Actual native prior logits sampled from bound _PREDICTIONS credit receipt, correct target rank/margin, actual W update norm/loss; softmax probabilities and signed CE components recomputed FP64 from these raw logits (not claimed source-dtype gradient bits). For B eventful positions, same frozen observed read algebra reproduces exact prior actual logits (max error0) and evaluates the raw score *immediately after actual W write*; this is not another physical forward, no teacher prefix injection in free generation.
|Arm|content prior EOS winner /10|old A winner /10|content prior mean target margin|same-read content mean margin gain|EOS already correct /10|same-read EOS mean margin gain|
|---|---:|---:|---:|---:|---:|---:|
|stock|9|1|−8.7114|+1.0633|10|+.4114|
|project+freeze|7|3|−9.2294|+.2149|10|+.1600|
|sham|9|1|−9.3791|+.4658|10|+.2464|
|sham+freeze|9|1|−9.3519|+.4643|10|+.2559|

All 40 genuine content positions across arms incorrect before and **still rank>1 immediately after actual same-read W update**; all 40 EOS positions rank1 before and remain rank1 after. Native content credit exists, but needed margin large (~−6 to−10), not a total absence of learning. First two eventful novel content ranks often thousands (both tokens initially untrained); after later B repetitions ranks 4–5 across arms yet huge negative margins. Projection protects span but restricts same-event learning gain (rank-one geometric tradeoff, not proof exact alignment across evolving states). Native EOS continues to be strengthened even when already correct. This motivates prospectively testing selective training-only W credit for already-correct STOP and a fixed longer B dose, not suppressing EOS at inference. 
All four A/B endpoint free responses show B0/8, not a heldout acquisition claim. [Machine analysis](credit-summary.json) includes raw logits rank/margin/foil/category and actual pre/post receipts. Original native and credit, projector, trace gzip files for each arm plus guards retained.
