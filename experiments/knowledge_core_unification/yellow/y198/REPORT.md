# Y198 exact summary-only CPU certificate in portable package
The lease used the full bound array only to discard it immediately.
Store original individual slack before refinement; reuse its buffer
for the summary-only certificate, while keeping existing full-bound
diagnostic available. Shared implementation, no numerical change,
same owner/epoch/authority constraints and fallback logic.

Two independently qualified original native archive cohorts, 36 actual
wrapper rows each, prechosen same source-only codecs, **all72 scalar
certificate values exact**. Nine alternating component-only repetitions:
3803 median8.019→7.794ms (1.03×), 3809 8.365→7.468ms (1.12×);
timing noisy, modest benefit. Three measured peak Python allocations
each seed **2,030,073→1,621,201 bytes (−20.14%)**; excludes actual W,
full projection, native runtime and whole-model memory.

Integrated inside inactive portable y176 CPUScoreLease only. Combined
22 focused tests PASS, including original independent archived full-bound
array parity, ties, all-weak/refinement limit, nonfinite and owner checks.
Integrated actual72 full CPU FP32 score/read receipts byte-for-byte identical
to previous y176 actual.json, all72 allowed and one full projection.
No native hook, GPU or whole-native speed claim. No default/main/shared.
