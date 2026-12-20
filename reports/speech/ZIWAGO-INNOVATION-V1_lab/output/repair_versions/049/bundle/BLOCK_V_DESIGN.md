# Block V — Observation Event Ledger and bounded continual adaptation

## Purpose and status

A token prediction is an event, not an observation of truth. The organism must
be able to connect actual physical ticks, a chosen token, a subsequently
observed target, the version of the representation and W, and the precise
adaptation result. This block implements a bounded disposable W-only prototype
with transaction-backed storage and reproducible archive experiments. No new
Torch/model run, no production or checkpoint changes, no native SLL.learn or
Mesh.learn, no autonomous language acquisition established. All candidates OFF.

## R — Causal observation ledger

`lab/event_ledger.py` stores a single committed branch per sequence, with the
prompt's BPE IDs, prefix, position, explicit snapshot reference, chronological
physical frames and their identifiers H(sequence, branch, tick), onset vs
continuation, chemistry clock, qualified Mesh final source, readout-view tick
IDs, exact feature/logit vectors, selected token, representation identifier,
W version/hash. The current span's fresh event is separate from view history.
An eventless span must produce zero features, zero logits and no chosen token.
A selected source requires a zonal spike. Previous ticks in a feature view
must already belong to this sequence. A representation change needs a separate
ledger; the identifier must bind the real upstream weights, feature policy,
clock and code provenance in future runtime. The archive pilot binds source
archive hash and capture path; snapshot is only a reference, not a stored
physical snapshot.

Two modes are explicit:
- `observed_stream`: predict first, only then accept a target from a trusted
  external observation or supervised example, use the actual observed token
  for the following context. This is prequential/teacher-observed prediction,
  not free generation.
- `free_run`: feed back the actual chosen token only. Can settle without an
  observation; a prediction never becomes its own training truth. An
  eventless step stops this sequence. End/EOS must be closed by the caller.

An observation references a particular unresolved prediction and unique
external evidence reference. A repeated observation or repeated evidence ref
cannot cause a second update. A caller must supply genuine observation
provenance; a string/hash cannot authenticate a sensor or prove semantic truth.
Wrong context association remains a caller error, not solved by this journal.
After a weight-version mismatch, record the observation but refuse the stale
online update; no queued old credit. Replay is a separate explicit operation.

Journal records form a SHA-256 chain over canonical JSON plus previous digest
and record number. SQLite indices and the weight snapshots are transactionally
updated with each journal entry. `BEGIN IMMEDIATE`, rollback journal, FULL sync.
Persisted W is authoritative: a successful commit links a target and one
version transition. On error, the database restores the previous committed W
and the pending prediction. No arbitrary pickle. Hash chain detects accidental
alteration (not a signature, nor a defense against a party rewriting the whole
chain; anchor the head externally when exporting evidence).

The prototype has finite record/weight limits, 128 MiB SQLite main database
page cap (journal and OS overhead extra), 64 MiB snapshot data cap, 2 MiB per
journal record, maximum feature width 4096, vocabulary 512, product <=1,048,576,
64 frames per token, 2048 default version slots. These are small-lab limits,
NOT scalable full-vocabulary persistence. On capacity limit stop and archive;
never erase evidence or circumvent the cap. A production design should use
chunked episode storage, periodic durable W checkpoints and verified rank-one
deltas, not duplicate entire W on every observation.

## S — Local adaptation, delayed observation, and consolidation

Given a genuine observation y and recorded frozen feature f, recompute

    e = onehot(y) - softmax(f W)
    g = P f
    delta W = delta (g / ||g||) (e / ||e||)^T

where delta is limited by the actual weight change and logit shift as in block
II. No update without fresh physical event; no new model target is manufactured.
A replay uses a prior accepted observation, current W and the recorded feature;
it recomputes CE and uses the same bounded rule. It is not a replay of old
eligibility or chemistry, nor a new physiological forward. All upstream weights
and the feature version must be frozen; no activation/eligibility snapshots are
fed into native learn. If E/T/Z/R, representation or conditioning changes,
old feature replay/anchors are not assumed valid: require actual re-encoding
with provenance and a new ledger/contract. Causal upstream credit from block II
remains a separate protected experiment, not part of this prototype.

`ReplayBank` is a bounded label-balanced round-robin queue (8 observations per
label default). It only schedules IDs of admitted observations. The journal
validates their membership. This is a supervised replay scheduler, not a
position-conditioned output mask. Policy does not infer a label from argmax.
MarginGuard from block II limits the current step so already-positive old
margins stay positive at fixed anchor features. Ties are not protected; this
is not preservation of all future responses or of a changing organism.

`ledger_sll_adapter.py` supplies a disposable CPU SLL bridge: compare actual
vocabulary, dtype, W, features, fresh gate and logits with ledger state. Float32
and float64 authoritative W are supported; storage is lossless float64 of those
values. Float32 step uses a small rounding reserve and checks actual change.
Sync W only after successful DB commit. If runtime copy fails, poison the adapter
and end the physical session; do not retry an already committed observation.
Restore from authoritative W only in a fresh disposable lab with separately
validated upstream snapshot. DB commit is **not** atomic with live physical
state. There is no beam fork/restore support, and no speculative learning.
A future branch-aware controller must commit only the chosen branch and restore
its full physical state plus history before resuming; snapshot reference alone
cannot restore the organism. The existing frozen Route has not been changed to
learn; its hash equality and evaluation_context must remain intact. Block VI
must add a separate protected observed-stream path rather than silently bypass
those frozen guards. Never call native learn for an altered feature map.

## T — Evidence reconstruction and resource-aware retention

`ledger_audit.py` reads SQLite read-only, independently reconstructs hash
chain, sequence/prefix transitions, physical chronology and view ownership,
observation/replay provenance, W versions, actual update norms, actual current
logit shifts and CE changes. For S025 count representation it independently
reconstructs the feature from packed event records (using the shared feature
specification implementation). It does not independently reconstruct every
optimizer/guard parameter or authenticate external labels. Full raw archive
hashes remain the source; compact archive records keep full chemistry and
numeric event fields with original canonical raw frame and row digests.

## Archive experiment (reproducible, not fresh language evaluation)

Source: SPEECH-025_evidence.zip SHA-256
`8ecc76d0e3b19cb12d8f5eb1cbcc4874bba029ae8758aa976a697ffea0537c9d`.
Six actual capture configurations, 480 distinct recorded token positions,
2634 physical ticks. Per config: 12 train prompts (48 positions), 4 held-out
and 4 reserved prompts (16 positions each). Count representation, six BPE
classes, unchanged archive features. Family0 (four complete TRAIN prompts)
is used to fit ridge W with lambda=.1 and set old anchors. The other two TRAIN
families are presented once, in recorded sequence order. All labels admitted
after prediction; no target argument in capture. Archive physical trajectories
are not regenerated. This is an offline prequential simulation with historical
observed prefixes; not actual live SLL predictions, not free-run, not a new
independent held-out corpus. All previous control data are DEVELOPMENT.

Fixed comparison:
- online_only: one attempted update per new observed position; no replay.
- replay_new_new: one online attempt and two new-bank replays per fresh position.
- replay_old_new: one online attempt and one old + one new replay per fresh position.
- guard_old_new: same attempt sequence with positive-margin guard.
The last three receive 530 attempts each, including 23 eventless no-ops;
507 updates applied in the two unguarded arms and 506 in guarded arm. Same
nominal norm budget .02 and current-logit cap .05; actual paths differ when
protection limits a step. No replay on eventless positions. Every old observation
is first recorded with learning disabled (ridge initialization separate).

| Arm | Old correct /96 | New correct /192 | New prequential /169 fresh | Heldout /96 | Reserved /96 | Actual path |
|---|---:|---:|---:|---:|---:|---:|
| Before |72|63|—|28|34|0|
| online_only |72|72|62|29|34|3.380|
| replay_new_new |71|80|66|30|33|10.140|
| replay_old_new |71|77|65|30|33|10.140|
| guard_old_new |72|77|65|30|33|9.902427|

Old baseline had 92 fresh of 96, new 169 of 192. Aggregate correct counts use
all positions (eventless counted as unserved). Guard protects 70 strictly
positive initial margins, all safe at end; two old correct tied-logit examples
lost, two previously incorrect gained. Unguarded new/new loses 4 old correct,
gains 3; old/new loses 3, gains 2. Online-only loses/gains none in this small
single-pass run. Thus replay did NOT demonstrate superior old/new acquisition
or development generalization; the protected replay specifically prevents
positive-margin forgetting at the known fixed anchors. Do not select the best
arm from these viewed development metrics. No free generation occurred.

24 disposable SQLite sessions, all read-only audits PASS. 1152 prediction
records and 1152 observations, 6616 repeated archived frames, 1014 explicit
replays, 3918 total journal entries, 1689 applied W transitions. Maximum
observed current logit-vector L2 shift .021937410656424 (< .05 cap). Zero stale
online updates in the archive stream (stale gate tested separately). 92
new eventless update no-ops. The example database is one guarded run, not the
full set of 24. It can be opened read-only using ledger_audit.audit; never
continue it as a new physical session. Full W snapshots consume extra memory
and disk; not the final storage optimization.

## Reproduction and addressed tests

    python -B lab/test_ledger.py
    python -B lab/audit_ledger_archive.py <SPEECH-025_evidence.zip> review/recomputed_ledger.json
    python -B -c "import sys; sys.path.insert(0,'lab'); from ledger_audit import audit; print(audit('review/ledger_example.sqlite'))"

16 tests cover duplicate observations/evidence/replays, stale credit refusal,
foreign history, onset and prefix chronology, free predicted prefix, eventless
abstention, replay policy, weight-version capacity, tampering, injected failure,
actual abrupt child exit before commit and reopening rollback, float32 mock
SLL sync and post-commit copy failure. Local filesystem/process test only;
not a power-loss durability claim on Windows hardware. No Torch import.

## Next protected decision (block VI)

1. First solve capacity and generation with frozen I-06/context/evidence-clock
   path, using new genuine BPE prompt families; do not stack all candidates.
2. Once readout has useful frozen free generation, paired actual CPU SLL
   observed-stream runs with W-only adapter. Same initial W, representation,
   physical inputs, observation schedule and budget. Compare no learning,
   native W update, bounded update and selected guard/replay. Record raw actual
   predictions BEFORE target observation; score future held-out free runs
   without learning or replay. Track first token, exact free response, old/new
   retention, eventless, margins, path and wall time.
3. Test small crash/sync/branch boundary before any continuation across jobs.
   Do not claim physical rollback from this DB; if a live job fails stop,
   preserve markers and records, and restart only under a new authorized slot
   with explicit validated snapshot. Do not reload full checkpoint.
4. Only after useful language and reproducible local W adaptation, add separate
   native-feature credit and valid current-tick chemistry/eligibility path. No
   upstream replay until representation/weight-version causal contract exists.
5. Event ledger is observation infrastructure, not an external language model,
   not a reward hallucination, not autonomous semantic verification. A natural
   text stream gives next-token observations; actions in the world require
   externally observed outcomes, explicit provenance and separate experiments.

No new protected model authorization in v0.5. No production edits or checkpoint.
