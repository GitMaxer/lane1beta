# CSA48 — Ordered local temporal transformations (negative default)

**Scope.** Forecast acceleration-window descriptors, not observed facts or
semantic time. Explicit adjacent times and same sensor role; no graph search,
native runtime, HKB factual updates or inferred intermediate facts.

## Locked real protocol
Official MHEALTH (UCI DOI 10.24432/C5TW22, 50Hz) and PAMAP2 (UCI DOI
10.24432/C5NW2H, 100Hz) pinned archive SHA in result manifest. Only the same
three accelerometers and activity/timestamp-or-row order are read; no ECG,
heart rate, gyro, demographics or magnetometry. Exact contiguous nonoverlapping
2-second windows, triples selected deterministically across uninterrupted
same-activity finite raw runs, up to 4 triples per actor/activity; PAMAP2
timestamp increments verified. MHEALTH row order has no independent clock
measurement. 470 and 224 actual triples, respectively (overlapping sensor
views: exactly 694 triples times 3 sensor roles, not independent evidence);
12 and 7 complete activities. Six predeclared seeds per dataset. MHEALTH
5 FIT/3 CAL/2 HELD actors; PAMAP2 4/2/2; whole held activities absent from
both FIT/CAL. All descriptors in each FIT triple observed, not interpolated.
HELD source t0 physically separate from t1/t2 audit file and prediction
commitment taken before audit. 12/12 replay commitments exact. No held tuning.
Actor-weighted per-feature errors normalized by FIT target coordinate scale;
reported mean of panel RMS, not pooled independent samples.

## Operators and strong controls
FIT group leave-one-out selects ridge lambda for final 2-step prediction;
separate actor CAL accepts fixed candidate when relative MSE gain >=5% over
persistence. Shared affine 1-step pooled on observed t0→t1 and t1→t2,
applied twice; direct t0→t2 strong full affine (both 576 bytes). Ordered
two rank1 **residual** maps each identity+rank1+bias (384 bytes), compared
with their reversed order and direct rank2 residual (320 bytes, stronger
smaller control). No-output persistence 0 bytes. Extra-information controls
are separately labeled (observed t1 persistence, velocity 2t1−t0, pooled
one-step at t1) and excluded from blind forecast comparison. FIT all methods
charged all observed 3x rows even direct can use only two. At serve, all
blind forecasts see only t0, not t1. Parameter bytes exclude source proof
and metadata, shared model retained once. No measurement of energy or network
latency. Equal cap 576 bytes, not exactly equal allocated bytes, explicit
smaller direct control.

Mean held RMS (known / entirely new activity):
| Method | MHEALTH | PAMAP2 |
|---|---:|---:|
| persistence | .3056 / .2890 | .9211 / 1.3583 |
| full direct | .2802 / .3746 | .7910 / 1.3372 |
| direct rank2 residual | .2850 / .3110 | .8381 / 1.2963 |
| shared 1-step twice | .2837 / .4121 | .7786 / 1.3322 |
| ordered residual | .2873 / .3246 | .8491 / 1.3088 |
| reversed order | .2875 / .3258 | .8480 / 1.3204 |
| observed t1 persistence (extra) | .3133 / .2826 | .8125 / 1.1434 |
| observed t1 velocity (extra) | .5425 / .4923 | 1.2721 / 1.7402 |
| observed t1 one-step (extra) | .2769 / .3635 | .7088 / 1.1489 |

648 summary rows / 24,300 repeated arm predictions over 36 role/split panels.
Ordered residual passes CAL 11/18 MHEALTH and 16/18 PAMAP2, direct rank2
13/18 and 17/18. On omitted contexts ordered beats persistence only 7/18
MHEALTH / 13/18 PAMAP2; direct rank2 9/18 / 14/18. Order shuffling barely
changes real score, despite controlled noncommuting rank1 shear (reversing
order has clear effect). Ordered residual median FIT 11.33/9.00ms vs direct
rank2 7.11/5.61ms (shared machine, indicative CPU only). Result gives no
robust reason to activate temporal orientation default. Simple persistence
especially strong when context shifts, actual intermediate reading strongest
new-context control. Forecast is not replacement for observation.

## Strict HKB component
Dedicated bridge reads only caller-declared same scope/context/role typed
three exact times with fixed integer spacing and exact identity on each
complete triple. Same actual-group source pins cannot be attached to
different caller actors. FIT/CAL actor groups distinct; missing/reversed
or malformed times, missing actual intermediate, duplicate identity/group
alias refuse. All current support frames compared exact including packet
association, numerical model refits and CAL validates, exact current start
query required, independent actual witness-group and identity. Output
explicit future timestamp and numerical forecast only, not a future HKB
frame or synthesized observation. Source authority unchanged. Controlled
HKB 16 FIT / 4 CAL / 4 HELD identities, 61 current calls (60 support +1
start), no future query read. Exact cold and post-unrelated held future
equal-value revision parity; relevant middle equal-value revision invalidates
support; missing middle revocation and counterfeit map refused. Fixture
is controlled synthetic, no native or real-HKB learned forecast claim.
Four focused tests pass. No automatic use or factual execution permitted.
