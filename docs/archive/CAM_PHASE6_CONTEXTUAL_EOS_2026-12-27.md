# CAM Phase VI — same-prefix contextual termination and local contrastive credit

**Status: synthetic native scientific diagnostic; no G3 acceptance, no production deployment.** Parent `127cb61` (CAM Phase V). Phase V restored initial event delivery in tiny recovered-training states, but immediate EOS still dominated. Phase VI distinguishes contextual stop/continue from a global EOS shift or length rule, and tests a training-only local native error term. No post-Mesh inference logit, EOS token, length budget or selection policy is changed.

## Paired independent benchmark

Each pair declares equal tokenized prompt length and two distinct prompt cues with exactly the same short answer prefix. One legal answer is `A EOS`, the other `A B EOS`, or `A C EOS` vs `A C B EOS` at the second decision position. Both sides use the same item sequence in the prompt; only the instruction cue differs. Two cue aliases (halt/next, done/more) and both fork positions occur in train and reserve. Training order alternates stop-first/go-first and reverses the family order on repetition. The fixture extends the existing tiny 32-token representation with synthetic family markers and instruction cue IDs; no tokenizer/model is fetched. The family markers and prompt combinations are disjoint between 4 train, 2 dev, 4 reserve families. Answer tokens and some prefixes deliberately repeat across splits, while held-out continuation combinations change. This is a toy compositional family split, not natural-language proficiency or unseen-token testing.

`cam_fork_eval.py` verifies strict tokenized shared answer prefixes, opposite unambiguous legal decisions, equal prompt lengths, distinct prompts, complete registered vocabulary and enough free token budget for EOS. It binds a private exact same-owner runtime/source/RNG anchor. Both free arms use the frozen Phase V target-blind readiness criterion (`max_zone_refractory_fraction <= .10`, awake and energy-admitted, ≤8 real quiet ticks) and native new-utterance ALIF release. Each case restores to that same prepared anchored state. No reference enters free generation. For each pair report unconditional **both-correct native EOS completions**, both reached shared prefix, both eventful actual fork distributions, both opposite strict margin signs, paired margin difference and literal output. Unreached, diverged or silent fork margins are absent, never zero. A deterministic position/last-token/shared-prefix-only rule has a both-correct upper bound of zero at matched forks; a global bias can shift both decisions but cannot guarantee opposite signs. The free onset query and raw logits digests also reveal whether different prompts collapsed to identical native inputs.

A separate historical native teacher-forced diagnostic localizes the same positional fork, using actual physical frames/query/logit digests. It may feed a reference prefix that the free organism never produced and preserves the historical teacher onset-adaptation policy rather than the standard free release. It shares the settled receiver but is **not** an equivalent free trajectory or a replacement for a missed free opportunity. Neither diagnostic generates text from a score override.

## Guarded native local training contrast

`cam_fork_credit.py` scopes a frozen `ForkCreditPolicy` to one explicitly disposable exact receiver and complete declared training-only curriculum. The training manifest, pair indices, target IDs and prefix positions are bound; the hook verifies the genuine owned SLL forward/physical window and consumes the original prediction through the current `learn` entry point. The objective uses the eventful actual full-vocabulary logits only. During STOP, the desired column is EOS and its competitor is the largest actual non-EOS logit (native order resolves ties). During CONTINUE, the desired column is the declared content target and the competitor EOS. Let `g = z_desired − z_competitor`, margin `m = 0.15`, temperature `T = 0.5`, and fixed gain `λ = 0.5`. In addition to original CE, the experimental objective is:

```text
L_local = L_CE + λ T softplus((m - g) / T)
Δe = λ sigmoid((m - g) / T) (onehot(desired) - onehot(competitor))
```

This is the bounded negative-gradient contribution to the **native local error vector**, zero-sum and supported on only two columns, with L2 norm ≤ sqrt(2) λ. The existing native transpose credit, projector learning, temporal encoder, mesh credit, physical eligibility and modulators receive the resulting error. The original CE telemetry remains separately reported; auxiliary loss, gap, applied slope and source logit digest are logged. No extra supervised credit is applied on eventless or held-gain-zero steps. Gain-zero reference keeps the original error unchanged byte-for-byte; the hook is inert outside the research scope. An independent autograd numerical reference checks the analytic two-column direction. No inference-time global EOS bias, threshold, output mask or posthoc correction.

Predeclared training comparison: ordinary CE/no recovery; matched physical CE-active and CE-hold-recovered-EOS; matched fork-only contrast with both recovery credit choices; matched all-legal contrast on each declared pair's actual training positions including common onset and final EOS, with both recovery credit choices. All matched arms use the training-only adaptive pilot's immutable physical exposure schedule, never outcome-adaptive extra windows in matched runs. Actual frame IDs are compared; equal physical cadence does not imply identical later events, update counts, learning state or memory. Two repeated training passes in one native wave (no held-out fitting). Dev and reserve are independently evaluated, with no parameter/model selection on reserve. The all-legal variant tests whether a fork-only objective is starved by early EOS; it may overcorrect into content repetition, which is an unconditional failure as well.

## Reproduction

```sh
python -m tools.probes.cam_native_phase6 --seeds 17 31 53 --repetitions 2 --out phase6.json
python -m pytest -q tests/test_cam_fork_credit.py
```

`run_fork_benchmark` also supports a caller-owned exact private trace anchor and explicit `ForkPair` inventory. It is not a live training API. No private G3 master was accessed, no G3/retention check or release acceptance occurred.

## Results — complete 3-seed predeclared comparison

Seeds 17, 31, 53; two training repetitions, 16 training pairs (eight opposite-fork pairs), 48 target positions per seed per arm. Seven arms × three seeds × six independent fork pairs (two dev and four reserve) × two prompts = **252 free rollouts and 252 separate historical teacher rollouts**. Totals: 3,228 measured physical training ticks across the seven tested arms (excluding the training-only schedule pilots), 3,182 measured physical ticks in the dev/reserve benchmark including readiness and teacher traces. Source SHA256 `be69a03d8d66fcbd2dc5b51a13e9d9293e71cb1958a785ca1431e443478fd014`. Every initial, settled and trained state restores exactly as verified in the receipts, with all matched training presentation frame IDs equal to the corresponding pilot schedule. Raw data: [`cam_phase6_contextual_eos_2026-12-27.json`](cam_phase6_contextual_eos_2026-12-27.json), `fixtures[].arms.*.training_rows`, `.fork_credit`, `.dev` and `.reserve`.

### Training: actual credit changed within matched physical cadence

Each arm has 144 target exposures across seeds. Held credit refers to actual recovered EOS targets; different native states can change event/hold counts even with a fixed physical schedule. The local contrast gain was fixed at 0.5; no out-of-scope inference action, no holdout parameter tuning.

| Train arm | Physical ticks | Native updates | Eventless targets | Held direct EOS credit | Extra local contrast applications / declared positions |
|---|---:|---:|---:|---:|---:|
| Ordinary CE | 384 | 97 | 47 | 0 | 0/48 |
| Matched CE active | 474 | 131 | 13 | 0 | 0/48 |
| Matched CE hold-EOS | 474 | 120 | 17 | 7 | 0/48 |
| Fork contrast active | 474 | 125 | 19 | 0 | 46/48 |
| Fork contrast hold-EOS | 474 | 122 | 14 | 8 | 40/48 |
| All-legal contrast active | 474 | 130 | 14 | 0 | 130/144 |
| All-legal contrast hold-EOS | 474 | 122 | 15 | 7 | 122/144 |

Physical exposure is matched for the six treatment arms, not for the ordinary reference. Updates differ due to actual event/learning trajectory changes; the holdout cannot identify an equal-state credit-only effect after these trajectories diverge.

### Reserve benchmark: contextual stopping still fails

Four reserve families × three seeds = 12 matched pair exposures or 24 individual free case exposures per arm. Repeated seed/family pairs are not independent semantic families. An eventful first decision is distinct from reaching the prescribed shared fork.

| Train arm | Eventful onset / 24 | Immediate/other premature EOS / 24 | Exact content + EOS / 24 | Both fork sides eventful / 12 | Both exact complete / 12 | Opposite signs / observed pairs |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary CE | 24 | 24 | 0 | 0 | 0 | unavailable (0/0) |
| Matched CE active | 21 | 21 | 0 | 0 | 0 | unavailable (0/0) |
| Matched CE hold-EOS | 12 | 12 | 0 | 0 | 0 | unavailable (0/0) |
| Fork contrast active | 24 | 24 | 0 | 0 | 0 | unavailable (0/0) |
| Fork contrast hold-EOS | 16 | 16 | 0 | 0 | 0 | unavailable (0/0) |
| All-legal contrast active | 24 | 18 | 2 | 2 | 0 | 0/2 |
| All-legal contrast hold-EOS | 24 | 17 | 1 | 2 | 0 | 0/2 |

All-legal contrast made more content trajectories accessible without losing onset in these reserve exposures. The active arm emitted two correct *short-only* answers in seed 17 (`neurons`, `sensory signals`); however the paired long answers stopped at the identical short prefix. Their stop/go EOS margins were (+0.40470,+0.41296), (+0.46714,+0.55372), both wrong on the continue side. Hold-EOS all-legal produced one correct short-only `predictions bottom-up` in seed 17, with (+0.24914,+0.20870) on the paired short/long fork; its other reached pair gave (−1.03992,−1.07966) and both repeatedly emitted `neurons neurons neurons neurons neurons`. These are neither contextual success nor knowledge retention; all 7 arm-level unconditional both-complete counts are 0/12. On dev (6 pair exposures per arm), fork-only and CE reached 0 pairs; all-legal active reached 2/6 and hold-EOS reached 1/6, neither with opposite signs or both correct. Active produced 2/12 individual correct dev completions. No model selection was done on dev or reserve.

### Where context collapses (and where it does not)

The native free onset query tensor SHA was exactly equal in stop/go **for dev family 5 on every seed and arm** (3/6 dev pairs per arm), despite distinct equal-length tokenized prompt cues. In contrast, all 12 reserve pairs per arm had distinct onset query tensors; equal raw onset logits occurred on 0,1,5,0,4,0,0 pairs in the seven arms respectively (often when one/both physical distributions were missing fresh evidence). Thus query collapse is one measured issue but is not a sufficient explanation for the reserve failure. The recovered-active/all-legal arms deliver distinct reserve queries and raw onset logits, yet stop/continue separation remains inadequate.

Historical teacher localization reached both eventful forks on respectively 12, 8, 6, 6, 6, 6, 7 reserve pairs per arm, and **zero** correct opposite signs in every arm. This includes ground-truth prefixes the free path never reached. For all-legal hold-EOS the mean paired teacher margin difference was +0.15276 across the seven measured pairs, but a positive difference alone is not evidence that the stop margin is positive and the continue margin negative. The conditional opportunity sets differ and are not directly comparable as equal denominators. No teacher forcing or EOS adjustment was used to rescue the free results.

The next mechanism should target physically delivered **query/prefix/episodic context discrimination** at matched fork states, not globally increase or decrease EOS. In particular, test paired context geometry and actual pre-Mesh source interventions at the same prefix; require opposite full-decoder margins and unconditional paired completion before declaring a gain. The current bounded local rule remains opt-in research only.

Default no-scope training cross-check: [`cam_phase6_default_training_parity_2026-12-27.json`](cam_phase6_default_training_parity_2026-12-27.json), parent `127cb61` versus Phase VI, seeds 17/31/53. The exact initial runtime, full cortex component, SLL component, RNG, clock, spiking metrics and strict native free rollout receipt match in all three cross-checks. Full raw posttraining runtime hashes differ across process runs; no full cross-process runtime equality claimed. Each checkout restored its own complete posttraining raw hash exactly after evaluation, 3/3 each.

Private, already paused, explicitly disposable local receiver evaluation:

```sh
python -m tools.probes.cam_fork_private --factory trusted_local:paused_receiver --anchor private.pt --anchor-receipt private.json --pairs independent_forks.json --level reserve --max-tokens 16 --physical-ticks 16384 --seconds 300 --disposable --out private_fork_report.json
```

The `pairs` file is a JSON array, each row `{pair_id, family_id, stop: {case_id, family_id, prompt, accepted: [short]}, go: {case_id, family_id, prompt, accepted: [long]}}`. The two family IDs must agree with their pair, and short must be a strict native-token prefix of long. No tokenizer, checkpoint or private case content is uploaded; the trusted local factory and exact paused receiver remain the caller's responsibility.

Validation on the cloud CPU: 17 new Phase VI tests (218 CAM tests total), selected CPU contract gate plus all CAM tests **3105 passed, 8 skipped, 15 subtests passed**. Separate Night Lab/native generation seam gate **1007 passed** (not additive as unique tests). Python compilation, exact source-receipt binding, default component parity and a private-CLI end-to-end synthetic one-pair exact-anchor round trip passed. GitHub CI includes a bounded one-seed native Phase VI fixture and uploads its receipt. No G3 or archived Connectome runs.
