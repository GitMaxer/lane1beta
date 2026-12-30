# Y171 no duplicate full vocabulary projection for certified packed read
Y163's experimental decoder_input wrapper computes candidate
full vocabulary logits for the FP32 certificate, then native
predict computes them again. Rather than alter native runtime,
first test isolated CPU FP32 scorer: calculate candidate once,
use identical score tensor when certified or byte-exact correction;
if uncertified and nonexact, full baseline projection once.
No target/answer injection. Same conservative full CPU IEEE
dot/add bound, same packed-only signed zero exactness (Y167).
Caller must verify owner/W revision, current fact/source/query
authority and full ordered vocabulary; no training or GPU use.
Actual qualified Y143 archives, Y161 source-only codec selection,
actual wrapper bases, exact original W chain and native reference
scores. Compare duplicate baseline vs single scoring exact scores,
allow/refuse, winner. Measure actual component only, matmul counts
and alternating CPU timing; no overall sequence speed claim.
