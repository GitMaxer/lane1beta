# G82 — sparse canonical path increments and equal observed-bit cap
GTQ2 preserves exact GTQ1 prefix paths, chooses minimal canonical
header per stage (uniform, binary mask, sparse index/value, dense).
Strict padding/order/range and canonical alternative rejection.
Explicit observed-bit quota proportional to actual observed facets
so fixed depth and progressive share actual maximum code budget.
Codec-only change exact stages/source/model; separate recipe and
decision hash. All 27 G80 typed actual-source panels repeated,
324 candidates/arm, zero false strict, identical source reads.

Measured radius: fixed depth6 57 strict/36,672 actual bits/6232B.
Requested dense 57 strict/34,498 bits/34,563B path.
Observed quota dense 57 strict/30,294 bits/30,362B.
Observed quota sparse 57 strict/same30,294 bits/11,094B
(63.5% smaller path vs dense), median CPU171.7→156.0ms;
still larger/slower than fixed (median36ms).
At depth3 18 strict, observed actual bits18,110 vs fixed18,336.
Impossible/exclusion early stop 108 each, sparse1786B vs dense2642B
(−32.4%) and fixed6232B, actual used6118 bits. No change in source
calls/bytes. Useful optional low-latency metadata optimization in
progressive mode, but fixed and simple early stop remain better
default for many cases. No source/semantic/native authority.
