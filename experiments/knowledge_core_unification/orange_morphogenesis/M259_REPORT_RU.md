# M259 — HKB-derived prospective residual through physical afferents

3 new full Flat2×128, seeds259101/111/121,4 held actor-distinct each; learned field from actual HKB packets as M252, use correction D=prediction−prior instead of whole future; teacher measured future−prior, same cue/Θ/prefix, 3600 physical ticks+192 warm,12/12 exact native references. Compare matched-direction whole future, wrong source residual, Gram rotation, zero. Native FrozenSourceAfferent normalizes incoming rich field, fixed gain2 means this is a **direction** test, not preserving residual magnitude. Actual measured delivered dose ~12.44, far above M247; all nonzero arms dose-matched within0.11%. No hardware power claim.

| Mode | branch MSE | Mesh MSE | spike hamming | dose |
|---|---:|---:|---:|---:|
| Residual |2.60839|.00053162|.00228882|12.43991|
| Full matched |6.06517|.00107877|.00445557|12.44102|
| Wrong source residual |5.31854|.00009815|.00098674|12.45065|
| Gram rotated |5.76923|.00121240|.00481160|12.43750|
| Zero |2.38475|.00071252|.00252279|0|

HKB numeric MSE .11770 vs prior .15359. Actual residual is much better than matched whole/mispaired/rotated on branch, but zero still better branch and wrong physical source still better spike/Mesh. Of 7 teacher-active, actual branch2.54973 vs zero3.02413, Mesh .00085996 vs .00122147, spike .003313 vs .004325; wrong source still better spike/Mesh. In five teacher-null cases actual causes false spike activation4/5, zero exact; actual branch2.69051 vs zero1.48961. No gate using future teacher. **Main issue is magnitude normalization with fixed gain**: even tiny predicted residual produces full dose. Next test explicit prior/source-bound magnitude-coded gain, not stronger force. [KIT](https://doi.org/10.1089/big.2016.0028).
