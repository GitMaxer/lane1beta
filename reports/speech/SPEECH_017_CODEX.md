# SPEECH-017 — Margin-aware native language credit (G3.10)
## Decision
Accept S016R as runtime complete / quality partial / replicated acquisition not demonstrated.
Do not rerun S016R. Preserve immutable evidence. New diagnostic candidate: a scalar
per-example multiplier of **actual** native SLL credit. No external model, no
pair-geometry covector, no dense derivative in candidate. This is a binary
synthetic task, not a production or speech proof.

## Frozen protocol
Use `runtime_plan017.json` SHA-256 `d5fc491058eba39f8e4d82ba2290170377c96b04659695402dfc29751a983b59`.
`protocol017.load_plan()` validates it. New runtime seeds 20262700, 20262701,
distinct from offline pilot seeds 20262600..20262603. 32 train, 32 held-out,
64 reserved examples; all three context sets disjoint. Same fixed S016
context construction. Reserve was previously unmeasured by S016R runtime;
it is an additional context split, not a new task distribution. No selection
of seed, contexts, tau, W, budget or thresholds using held-out/reserved results.
Exactly 16 minibatches of eight per trained arm, shared schedule, each
step L2 .008, path .128, checkpoints 0/8/16. Frozen, Native (=S016R
Diagonal Legacy), Margin (=same local trace with weighted native credit).
Two runtime seeds keep training captures 2*2*16*8=512, plus controls.
Use existing production alpha=.15, rho=.70, fixed chemistry/modulation
as S016R. Common Z0/R0/E/T/W0 per seed; W0 ridge fit on train only,
then freeze R/E/T/W0. No fit or update on held-out/reserved.

## Mathematics
For binary logits l and target y, m=l_y-l_(1-y), ordinary loss
L=log(1+exp(-m)), candidate loss L_tau=tau*log(1+exp(-m/tau)).
tau=.1 is fixed before model data. Since d(-L_tau)/dm=sigmoid(-m/tau),
scale actual native CE credit by
q= sigmoid(-m/tau)/sigmoid(-m).
q lies in [0,2] in this binary setting, is 1 at m=0 and tau=1 is identity.
`margin_credit.margin_weight` uses stable logaddexp. Multiply the **validated**
raw native vector by q once, before contraction with the same local Z trace
and averaging over the eight examples. Native arm uses identity multiplier.
No additional divide by 4, no modified forward logits, no new decoder or
temperature at inference. The derivative ratio is exact for binary logits;
the upstream default-off VJP and diagonal sensitivity remain approximations.
This is supervised error modulation in a lab, not a biological/locality claim
about the full learning signal. Do not apply formula to multiclass SLL.

## Runtime adaptation / fail-closed gates
The included `ZIWAGO_SPEECH_016R_task.zip` is the exact prior task (SHA
8240386a444645a3d06b30bab53e64c11492862c2a6243dd4a5e2366be3d2908).
Reuse its actual adapter, validated bootstrap, launcher and isolation.
New runtime runner/launcher adaptation is required; this package does not
claim a completed Windows executable. Do not simply run prior S016R unchanged.
Build in new SPEECH-017_lab with no old ledger. Use explicit project-root
and existing Python 3.14.6 isolated venv, -I -B. Keep all source pins,
provenance and production hashes, actual protected argv validation BEFORE
slot creation, one new CPU-only slot, 55% total/40% free RAM, minimum
2e9 bytes, 40% CPU, one Torch thread, CUDA hidden/uninitialized, 100s
internal deadline with 6s reserve and external watchdog 120s. No retry.
No Torch outside protected job. No full organism/checkpoint, production edits,
physiology/event gate changes, normalization VJP or Mesh.learn changes.

Before model slot:
- Verify package and nested manifests and frozen plan. Import actual chain
  and validate actual constructor and same real bootstrap parser/argv in dry run.
- Run 10 supplied pure tests plus inherited tests and full new paired mock
  including both seeds, both trained arms, reserve endpoints, reset controls,
  early deadline, invalid credit, schedule/ID collision, partial completion,
  frozen hashes, budget mismatch and actual command with paths with spaces.
- Bind new seed namespace consistently in *all* adapters (S015 `_seed_code`,
  S016 registry, control/replay ID functions); use distinct codes for arms,
  checkpoints, splits and controls. `protocol017.replay_id` supports 64 indices,
  stride 100 and signed int32 tick IDs. Test actual adapter formula; if a reused
  helper restricts indices to 32, use two explicit disjoint replay codes for
  reserve chunks of 32 and maintain correct sample IDs. No ID reuse except
  declared exact baseline repeat with identical input/state.
- Ensure no import Torch, no output/model_job_01 or ledger on dry run.
  If preflight fails, archive and stop before spending slot.

In model job, preserve S016R baseline replay / eventless / zero-credit gates.
Only capture target after forward. Four physical Mesh ticks, one final
decoder frame, denominator=4. SLL.learn and Mesh.learn on disposable learner;
validate raw mixed tolerance and relative L2 BEFORE scalar multiplication
(`protocol017.weighted_capture`); record raw logits, target, raw credit,
expected reference, q and scaled credit, sample/tick IDs, frame contracts,
disposable weight deltas. Validate actual captured vector not replaced by
reference. If margin q=0, zero contribution is legal; zero whole batch
direction cannot be turned into update. Preserve topology, row simplex,
frozen weights, nonfinite guards and actual L2. Use same batch indices in
both arms. Compute both proposed updates on separate current states before
commit; if either invalid, skip both and log failure (no replacement or
extra steps). Record proposed and committed outcomes and partial data
durably. For full outcome require 16 accepted steps in both arms. Do not
allow a completed scheduler flag to substitute for evidence.

Baseline, checkpoints 0/8/16 for train/heldout; frozen baseline can be used
as read-only comparator with exact replay check. Score reserved on baseline
and endpoint of each trained arm; no update/selection/early stop based on
heldout/reserve. Final-probe reset checks on heldout and reserve at baseline
and endpoint; require identical pair logits, 50% unconditional accuracy,
full support. Check 32/32 and 64/64 eventful. Preserve unscored eventless
records; no NLL imputation. Check common support and independent rescore
from raw logits. Use `protocol017.branch_complete` for trained branch
completion plus actual pair/identity, control, ID, frozen invariants and
terminal checks. Save exact executed sources and hashes before launch.

## Predeclared screens
For each seed and each trained arm:
- Held-out quality: gain ordinary (untempered) NLL >=.005 vs frozen AND zero
  individually lost previously correct examples, full support and complete
  budget. Acquisition: quality and >=4 newly correct of 32 if baseline
  headroom>=4; otherwise NOT_TESTABLE_HEADROOM. This is deliberately stricter
  preservation than S016R's no-net-loss criterion; no retrospective changes.
- Reserve retention: ordinary NLL non-increase vs frozen, zero individually
  lost baseline-correct examples, full support and valid reset. Report
  NLL, correct count, gained/lost, pair rank and pair-both-correct.
- Candidate advantage screen: margin must pass held-out quality and reserve
  retention on both complete seeds, have held-out correct >= Native on both
  and >=2 more correct on at least one, and reserve correct >= Native on both.
  This is a diagnostic superiority screen, not proof of statistical advantage.
  Acquisition reproducibility requires both seeds eligible and both pass;
  otherwise no replicated acquisition claim. If baseline ceiling, report
  NOT_TESTABLE, never replace seed.
- Always report ordinary NLL relative to native, even if margin improves
  accuracy but worsens relative NLL. No selection on heldout or reserve.
  No statistical significance claims, no production promotion.

## Evidence and disposition
Save raw JSONL, independent rescore, plan hash, exact executed files,
preflight tests/mock/argv dry-run and resource/ledger logs, REPORT.md.
If deadline stop, preserve actual partial status. One new protected model
job only. Create SPEECH-017_evidence.zip (no checkpoint/venv), CRC and
SHA manifest. SPEECH-018 not authorized. Do not modify previous S016R data.

## Architect work
`audit016r.json`: raw endpoint rescore and pair ranking; 208 evidence
manifest entries. `offline_margin.json`: 12 NumPy branches, four disjoint
topology seeds; prior S014 saved E/T, not live S016R encoder measurements;
all 8 trained paths reach .128 and reset controls pass. Margin improves
heldout accuracy relative to native on 3/4, ties one; ordinary NLL gain
smaller on all 4; reserve loss of two baseline-correct on one seed.
Pilot is hypothesis-generating, not live evidence. `REVIEW_TESTS.log`:
10 pure tests passed with no Torch imported; unrelated container startup
warning in stderr is retained. No protected model or Windows launcher
was executed by architect.
