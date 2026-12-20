# SPEECH-016 — G3.9 Native Language-Credit Generalization Screen

## 0. Decision and scope
S015R saved data are COMPLETE, despite immutable runner terminal PARTIAL_OR_BLOCKED.
The completion bug is a learned step-zero checkpoint inheriting PASS, whereas the
predicate expected CAPTURED. Do not rerun S015R. Native captured SLL credit + diagonal
Z sensitivity passed NLL preservation on both seeds; acquisition was demonstrated on
one eligible seed, the other at ceiling. No claim of speech or production readiness.
`audit015r.json` is the architect's independent endpoint-logit/credit-record audit.

S016 asks whether the same mechanism retains and acquires skill on a larger,
context-disjoint paired order task, across FOUR fresh topology seeds. It is an
engineering screen, not significance testing or full organism trainability.
No new plasticity mechanism is authorized. Do not tune from held-out results.

## 1. Immutable experimental design
Use `runtime_contract.load_plan()` and the exact `runtime_plan.json` from this package.
Do not regenerate split or schedules with Windows NumPy; do not select seeds by baseline.
Runtime seeds 20262500, 20262501, 20262502, 20262503. Offline pilot seeds are
20262400..20262403, distinct from runtime. The pilot used the same context split,
not the runtime topology seeds; this is a cross-implementation screen on new graphs,
not blind validation of the task design itself.

Each context is (a,b,d,p,q): a in {0,1}, b in {2,3}, d in {4,5}, p in {2,3},
q in {0,1,2,3}. Two order classes share exactly the same event multiset and final
probe. Four physical ticks: zone0 first a/b, zone0 second b/a + zone1 d, nuisance
at tick 2 (zero, zone0 pop4, zone1 pop2, zone1 pop3 respectively), final zone1 p.
Unlike S015R, the final probe populations are 2/3 (previously 0/1). Same context
always stays wholly in one split. Of 64 contexts, train=16, heldout=16, reserve=32;
32 examples each train/heldout. The reserve is not used or scored in S016. Both
splits have two contexts per (p,q) stratum. No label enters forward. Dataset target
may enter native learning only after the actual forward capture, and scoring.

Primary arms: Frozen (unchanged Z0) and Diagonal Legacy (actual native SLL credit
plus S014 local_trace, S015R mixed gate). No Exact CE or trace training arm in this
model-job; exact CE direction is optional per-batch research diagnostic only, never
fed to candidate. No VJP promotion. Same alpha=.15, rho=.70, 2 zones × width6,
k=3, seed-2026 actual E/T, train-only ridge W0 (lambda=.1), frozen E/T/W0/R.
Chemistry: DA=.5, NMDA=1, ACh=.5, task modulation=.65. Copy actual initial E/T
from SLL as S015R and record hash; pilot uses saved encoders only as a reference.

16 scheduled proposals, each uses exactly 8 examples (4 paired contexts) from
that seed's fixed schedule. Each of four epochs includes each train row once.
Budget .008 L2 per accepted step, accumulated path .128, active-row tangent,
unchanged topology, row sums, no prune. 4×16×8=512 training credit captures,
plus baseline controls. Do not fill rejected steps with extra attempts. This is
mini-batch research training, not online autonomous plasticity. Relative to S015R
only task breadth, seed count and batch composition have changed; not step budget.
Checkpoints 0,8,16 on all 32 train and all 32 heldout examples. At 0/16 reset
control replays only the final probe with same Z/R/E/T/W0. No held-out refit,
calibration, step adaptation, early stopping for quality, or sample replacement.

## 2. Implementation: reuse successful S015R adapters, not its old scheduler
Nested ZIWAGO_SPEECH_015R_task.zip is the exact previously tested package. Verify
its own manifest and the new S016 manifest. Extract it into an isolated copy in
S016 lab. Reuse shared bootstrap, production pins, ActualBackend, native credit
capture, replay parity, _projection, _fit_w, _make_q and the Windows limiter.
Keep the original S015R archive byte-exact. New S016 runner/launcher adaptation is
required; do not run the old S015R entrypoint. Keep original prior helper sources
pinned, and explicitly record any S016 lab-only modifications/new hashes. No
output/ledger from S015R is reused. Keep import origin checks; avoid same-name
module cache collisions with this task's pure reference helpers. The runtime plan
and contract can be imported under a unique explicit module name from S016 root.
The pure reference files supplied here are copies of executed S015R helpers.

Important known hardcoded assumptions in S015R: `_prepare_seed` and
`_forward_rows_for_checkpoint` use len==16; `_train_one` post-step uses len==16;
`_capture_batch` and `_post_step_rows` use state['train'] (all rows). Adapt them
for 32 full-set and 8 current-batch rows, never mutate the canonical train list.
No call to old full-batch _train_one unchanged. Use explicit batch arguments.
Baseline W0 uses all 32 train rows, actual features, not heldout. Repeat baseline
trajectories exactly. Baseline reset must show paired logits equal, accuracy .5;
record full-vs-reset difference, and do not claim information if equal.
Use actual native gate, eventless recurrent-only, and zero-credit controls per seed.
Do not treat absence of a baseline/credit/control result as a pass. If a seed is
blocked, record its reason, continue other scheduled seeds if safe; do not replace.

REPLAY IDs: replace the old S015R _seed_code helper (64-stride not appropriate
for expanded index ranges) with `runtime_contract.seed_code`. Keep S013
`replay_id(seed, code, index)=seed*10+code*100+index` using the expanded code.
Use disjoint local codes: cal=10, baseline train=11, heldout=12, reset=13;
native gate=20, recurrent-only controls=21..52, training native=100+step,
post-step=200+step, checkpoint train=300+step, heldout=400+step,
reset=500+step. Replay repeat deliberately reuses original baseline ID; otherwise
no collision. Index within batch or full-set 0..31; record global sample ID.
All real captures: four physical Mesh ticks, one final decoder frame, one final
zonal/recurrent eligibility and chemistry sample, denominator=4. S015R mixed
atol/rtol/global L2 unchanged; no second /4. Snapshot actual disposable weights,
retain real credit; do not substitute NumPy or apply disposable E/T/W/Z/R deltas.

At each step round-robin the four seeds. For each scheduled batch: capture all 8
actual credits with frozen parameters and current Z; require eventful parity,
finite and valid IDs and branch smoothness (existing local tie/clamp gate). Compute
`lz.batch_direction(..., 'diagonal_legacy', captured=actual_rows)` or equivalent
sum of local_trace × actual destination credit; no dense sensitivity in candidate.
Project tangent, propose norm .008, evaluate all 8 batch rows on fresh instance,
check support, topology, budget and immutable frozen groups before commit. No
step-quality accept/reject based on heldout or training NLL. Record source switches.
If rejection, log it and do not commit; no replacement step. Always record actual
step and path, source hashes and checkpoint rows append-only. Check deadline before
each real forward/capture and each complete checkpoint; if partial record NOT_RUN/
PARTIAL and do not commit incomplete batch. Prefer completing all primary arms;
no optional training arms or reserve evaluation in this job. 100s internal deadline
with 6s reserve and 120s external watchdog. No extensions.

## 3. Evidence-derived verdict (fix the S015R failure class)
Use `runtime_contract.score_logits` (raw row id, target, bool event, logits) and
`branch_complete` on chronological candidate batches/checkpoints. The latter
requires new step-0 status CAPTURED, 16 accepted batches, 8 successful captures
per batch, path consistency, frozen/topology/support booleans and full checkpoint
support/reset. Emit step 0 as explicit CAPTURED, not inherited PASS. Compute
completion from records, NOT scheduler flags. Frozen can alias identical step-0
rows explicitly; record frozen Z/R/E/T/W0 hashes and no update. Verify raw
successful captures correspond one-to-one to recorded batch IDs/ticks; do not
manufacture booleans for helper. Save actual endpoint logits, all scores and per-ID
transitions including regressions. Independently rescore persisted JSONL before
final evidence archive. Test this exact end-to-end status path with mock backend;
assert both successful COMPLETE and injected partial/error outcomes. No stale
summary values. Use ordinary Python bool/int/float serialization, allow_nan=False.

Predeclared quality per seed: complete path/support/reset, heldout NLL decrease
>=0.005 and no net loss of correct answers. Acquisition requires >=4 additional
correct of 32 and quality pass; if baseline errors <4, NOT_TESTABLE_HEADROOM,
never acquisition PASS. Report gained/lost individual IDs even if net positive,
pairs both correct, and per-context pair margins. A separate stricter descriptive
retention flag is zero lost correct IDs (not primary screen). Four seeds reported
separately, no pooling as independent examples. Overall quality requires all 4
complete and pass. Replicated acquisition requires all 4 complete and quality
pass, >=2 eligible seeds and EVERY eligible seed passes acquisition; otherwise
not demonstrated (or not measured if incomplete). Use `overall_screen` with all
fixed seed denominators. These are engineering thresholds, not a significance test.

## 4. Preflight / protected launch
Use existing isolated .venvs/speech013r_py314/Scripts/python.exe with -I -B.
No dependency upgrades or production environment changes. Preflight: verify all
SHA manifest entries, full actual bootstrap chain WITHOUT Torch, production API,
exact adapter constructor contract, source origin/pins, compile/static unresolved
names, S016 14 pure tests and all applicable inherited 60 tests (unchanged tests
run against preserved S015R baseline), plus new full actual-adapter mock
orchestration covering 4 seeds, 32/32 split, 8 batch size, checkpoints 0/8/16,
completion, deadlines, tick namespaces, eventless, zero/mismatch, serialization.
No Torch import before protected job. Snapshot executed sources/hashes before slot.
One new protected CPU model-job authorized, no retry. RAM cap min(55% total,40%
free), minimum 2e9 bytes; CPU 40%, Torch 1 thread, CUDA_VISIBLE_DEVICES=-1, CPU
placement and CUDA uninitialized. External watchdog 120s. If preflight fails,
stop before slot. Preserve errors. No full organism/checkpoint/production changes,
physiology/event gates/Mesh.learn edits, no Normalization VJP change. Candidate
only in lab; not production-ready even if screening succeeds.

## 5. Deliver evidence
SPEECH-016_evidence.zip: exact executed sources and hashes, frozen plan/hash,
raw append-only JSONL, per-seed curves 0/8/16, every actual credit/batch, reset and
quality verdicts, true denominators and completion, independent raw rescore,
preflight/test/mock/ledger/resource logs, REPORT and SHA manifest. No checkpoint
or venv. If job partially completes, preserve it and do not retry. Do not begin
SPEECH-017. The architect executed NumPy-only pilot and 14 pure tests; Windows
launcher and real runtime adaptation have not been executed by the architect.
