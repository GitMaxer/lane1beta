# Y164 independent cross-arm W versus physical-read replication
Exact archived source and full FP32 readout matrices for Y136
3803 and Y150 3823. Original same-current-W0, source Q and
held B pixels/features exactly match; each original actual
teacher update and W before/after chain independently recovered.
The grid entries are correct first tokens, diagonal native
observations (all natural EOS), other cells detached scores.

| Seed | W stock / read stock,quarter | W quarter / read stock,quarter | W Shapley | read Shapley |
|---|---|---|---:|---:|
| 3803 |22,22|26,26|+.075082|−.000385|
| 3809 (Y160) |11,11|15,15|+.173684|−.006955|
| 3823 |22,23|25,24|+.094622|−.011916|

Nine of the ten actual correct first-token gains are W-only;
one 3823 gain works with either isolated changed W or read.
No losses. All three weight effects are positive, all three
mean physical-read effects slightly negative; mean held-read
cosine .999999962/.999967/.997701. Teacher feature cosine
.999999986/.999998/.994698. This supports a primarily readout
learning-interference mechanism rather than a beneficial change
in physical geometry; not identity of the physical trajectories.
Exact observed completed responses 55→65/108; do not extend
this to detached counterfactual complete speech.
