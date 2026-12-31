# P121 — immutable role-scale codec with source-qualified calibration

P119 demonstrated role calibration MSE improvement, but no persisted
schema or drift guard. Implement detached calibration plan with exact
source/group evidence digests, frozen 3-role 6×20 raster schema, bounded
unit source vectors, no per-query scale, canonical checksum/restore.
Vectorized raster generation must be bitwise equivalent to existing
native per-role encoder and decoder on valid no-duplicate observations.
Decode does not infer a fact from a SHA. Duplicate events or unexpected
slots refuse; missing fraction >.25 in any active role refuses.
Encoding excessive clipping (>1% all 192 active source coordinates)
refuses rather than silently publishing. This is a conservative safety
gate for a *candidate* codec, not a native activation rule.

Replicate on three fresh Flat CPU seeds 10371/10373/10379, larger
independent multilingual-name BPE corpus with English observed verbs
and explicit ordered mention bounds. 12 calibration pairs×4 verbs×2;
24 held pairs×6 verbs×2. Separate genuinely observed source SHA/group.
Capture boundary failures separately, not invent missing token views.
Compare fixed .5, global calibrated, role calibrated exact same raster
period, events and fixed jitter/drop. Report all matched, including
refused records; for accuracy use common accepted cohort if any
refusal, and report overall coverage. Stress known concentrated
outlier source, excessive loss, duplicate, foreign/stale plan, bad
scale/pin/snapshot, group replay. Nearest original anchor diagnostic
not semantic. Gate: clean MSE improves over global and fixed on all
seeds at >=95% held coverage, no extra wrong anchor on matched accepted
sources, no unexpected raster mismatch/refusal, clipping/out-of-support
guard verified. No changes to Flat or main. Performance measurement
separate and not promotion criterion.
