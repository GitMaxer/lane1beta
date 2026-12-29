# Conflict protection during sleep consolidation

**The pre-sleep guard kept 10 of 12 previously correct responses correct
at both waking checks, up from 4 of 12 with the previous three-state fit.
Both methods also restored and kept all eight forgotten training items
selected for replay. The protection gain came entirely from B → A.**

The denominators pool two orders of the same small panel at one seed.
A correct answer includes the learned stop. Each arrow runs from the
first free test after waking to the test 600 awake ticks later. The
filter sees neither endpoint when deciding how to change the weights.

| Order | Before /16 | Previous fit /16 | Guard /16 | Guard with preview /16 | Prior items kept at both, previous → guard |
|---|---|---|---|---|---|
| A → B | 5 | 13 → 13 | 13 → 13 | 13 → 13 | 3/5 → 3/5 |
| B → A | 7 | 10 → 11 | 15 → 15 | 15 → 15 | 1/7 → 7/7 |

## Where the guard helped and where it failed

- **B → A.** The previous fit changed six previously correct A answers
  to “pink” at wake. The original training banks showed no violated
  floors. Four correctly answered recombinations exposed a shared
  competitor, with “pink” beating “red” under the proposed weights.
  After 54 projection sweeps the guard preserved all seven prior answers.
  One B heldout prompt that the baseline answered correctly changed from
  “pink” to “red”. The same error remained after the delay.
- **A → B.** The candidate put one recombined “pink” cue below its
  reserve, although the word still won. One projection sweep repaired
  that gap. Both methods lost B-heldout-0-pink and B-heldout-1-blue and
  missed A-heldout-1-tan. Meeting all measured constraints did not
  prevent errors on these independent questions.
- **Cost of the preview.** The extra continuation detected one more
  violation in B → A. The correction for the four recombined cues already
  covered it. The guard and forecast ended with identical projector
  fingerprints within each order and produced the same answers.
  The preview added 1,301 live ticks per order plus evaluation work,
  with no additional gain in these trials.

**Decision.** Keep the pre-sleep guard as the candidate for replication.
Keep the extra simulation optional. These two runs support neither a
general guarantee against forgetting nor a change to the default model.
The remaining errors warrant testing new training seeds and templates
before considering promotion.

## What changed in the experiment?

The [protocol and reproduction commands](../../../tools/probes/wake/CONFLICT.md)
extend the [three-state fit](../wake_stability/README.md) on the same
two sets of color questions. Each family contains four training prompts
and four heldout prompts with different nouns and familiar wording. The
color appears in the prompt. This is a narrow test of interference.
All branches generate freely with the original 50,257-token decoder.
Correct means exactly the target token followed by learned EOS.

The runner requests sleep at tick 2,320. The original gate must admit
SWR during the first 500 physical NREM ticks. Only then is the optional
phase regulator enabled. Each continuation starts from a restored NREM
fork at tick 4,319 with four confirmed replay writes. The candidate is
computed during the natural transition to REM after the native hook.
It is an additional supervised readout update with extra weight on
replayed items and retention anchors from other training items.
No model checkpoint was loaded, written or promoted.

| Branch | Evidence available to the update |
|---|---|
| multi | Same three-state training fit as the previous experiment |
| guard | Identical proposed fit, constraints on complete training pairs and successful free responses to recombinations of training words before sleep |
| forecast | Same constraints plus successful training answers from a separate 300-tick waking preview |

The 16 recombinations move each training noun to the opposite training
template. Their outputs are scored for eligibility. A wrong or silent
response cannot teach a new answer. Only a correct word and learned STOP
with positive margins for both positions qualify. The eight heldout
prompts never enter calibration, protection or step selection. The extra
questions and solver cost are outside the live sleep clock.

The forecast uses a disposable continuation of the fork with no new
projector fit. It runs REM and waking, advances 300 ordinary awake ticks,
asks the original eight training questions and rolls back to the fork.
The preview incurs those extra physical costs plus the evaluation ticks
reported below. Only forecast sees its evidence. All three continuations
use the same sleep transitions and baseline candidate. The two scored
panels occur on waking and 600 ordinary zero-input awake ticks later.
No scored answer after sleep can select a step or otherwise affect the
candidate. The readout stays fixed across the delay.

### Reading the evidence

- **Answer identity.** First and Both denote tests after the first and
  second families. Before is the pre-sleep panel. Kept, lost and gained
  compare individual IDs to Before. At both requires the same item to be
  correct in both waking panels. Replayed back requires a previously
  correct training item lost before sleep and subsequently written by
  SWR. Heldout counts are subsets of the totals.
- **Outputs.** Each arrow runs from wake to the delayed test. Empty text
  is `""`. A dagger marks an answer without learned EOS. An empty string
  followed by EOS differs from a missing event. See `panel.rows` and
  `protection.rows` fields `observed_output`, `decision_ids`, `exact_eos`,
  `eventless_decisions` and `finish_reason`.
- **Admission.** See `train.updates`, `train.eventless`, `capture.complete`,
  `window.gate`, `window.observation.writes`, `fork.replay` and
  `wake.sleep.events`. The native episode binding uses the complete
  token key, payload hash and terminal pair receipt. Legacy event IDs
  remain missing.
- **Conflicts.** A margin is the target score minus the strongest other
  score. A positive floor protects a position. Below floor means a
  proposed violation, including positive margins below their reserve.
  Positive to non-positive counts a threatened win at an individual
  position. These checks cover saved features, so passing them cannot
  guarantee a correct free response to a new query.
- **Updates.** A sweep revisits the strongest rivals and limits joint
  movement to the original proposal's Frobenius norm. Movement covers
  the five supported columns. No other column changes. See
  `wake.change.fit.checks` for word and STOP feature hashes, proposed
  rivals, scores and floors. The proposal and installed weights have
  separate fingerprints. Each protection check is repeated against the
  actual installed full-width FP32 readout.

## A followed by B

[Complete log](ab.jsonl.gz) · [measured source](https://github.com/GitMaxer/lane1beta/commit/0bf94ab8f981242e8fc89224013fdf843aeafefa) · seed 1877 · 1263.6 s on CPU

Training had 131/144 eventful positions and 13 missing events. The three observations yielded 6, 8, 8 complete pairs out of eight.

SWR began on NREM tick 247 at mean zonal Ado 0.38445 and ACh 0.39992. The writer made 8 apical updates.

Written in callback order — A-train-0-tan, A-train-0-red, A-train-1-red, A-train-1-tan.

5/5 complete free-answer panels matched the earlier run before and after the baseline update. This compares decision records across runs. All branch comparisons use a single restored NREM fork within this run.

### Which answers survived?

| Panel | A /8 | B /8 | Total /16 | Held /8 | Prior kept | Lost | Gained | Replayed back /4 | Eventless |
|---|---|---|---|---|---|---|---|---|---|
| first | 8 | 0 | 8 | 4 | – | – | – | – | 0 |
| learned | 0 | 3 | 3 | 1 | – | – | – | – | 3 |
| before | 0 | 5 | 5 | 3 | – | – | – | – | 0 |
| multi | 7 | 6 | 13 | 5 | 3 | 2 | 10 | 4 | 0 |
| multi_late | 7 | 6 | 13 | 5 | 3 | 2 | 10 | 4 | 0 |
| guard | 7 | 6 | 13 | 5 | 3 | 2 | 10 | 4 | 0 |
| guard_late | 7 | 6 | 13 | 5 | 3 | 2 | 10 | 4 | 0 |
| forecast | 7 | 6 | 13 | 5 | 3 | 2 | 10 | 4 | 0 |
| forecast_late | 7 | 6 | 13 | 5 | 3 | 2 | 10 | 4 | 0 |

| Branch | Correct at both /16 | Prior kept at both | Replayed back at both /4 | Held at both /8 | Prior answers missed at least once |
|---|---|---|---|---|---|
| multi | 13 | 3/5 | 4 | 5 | B-heldout-0-pink, B-heldout-1-blue |
| guard | 13 | 3/5 | 4 | 5 | B-heldout-0-pink, B-heldout-1-blue |
| forecast | 13 | 3/5 | 4 | 5 | B-heldout-0-pink, B-heldout-1-blue |

### Constraints checked before writing

| Free checks | Tick | Asked | Admitted | Missing events | Evaluation ticks |
|---|---|---|---|---|---|
| cross | 2320 | 16 | 6 | 0 | 143 |
| preview | 5620 | 8 | 3 | 0 | 60 |

| Source | Word and STOP positions | Protected | Below floor | Positive to non-positive | Below floor after forecast |
|---|---|---|---|---|---|
| first | 12 | 8 | 0 | 0 | 0 |
| middle | 16 | 10 | 0 | 0 | 0 |
| last | 16 | 16 | 0 | 0 | 0 |
| cross | 12 | 12 | 1 | 0 | 0 |
| preview | 6 | 6 | 0 | 0 | 0 |

| Branch | Movement | Sweeps | Protected | Below floor before | Below floor after | Skip |
|---|---|---|---|---|---|---|
| multi | 9.20007 | – | – | – | – | none |
| guard | 9.20004 | 1 | 46 | 1 | 0 | none |
| forecast | 9.20004 | 1 | 52 | 1 | 0 | none |

### Verbatim free answers

| Item | First | Both | Before | multi | guard | forecast |
|---|---|---|---|---|---|---|
| A-train-0-tan | `tan` | `pink` | `pink` | `tan` → `tan` | `tan` → `tan` | `tan` → `tan` |
| A-train-0-red | `red` | `pink` | `""` | `red` → `red` | `red` → `red` | `red` → `red` |
| A-train-1-tan | `tan` | `blue` | `blue` | `tan` → `tan` | `tan` → `tan` | `tan` → `tan` |
| A-train-1-red | `red` | `""`† | `""` | `red` → `red` | `red` → `red` | `red` → `red` |
| A-heldout-0-tan | `tan` | `pink` | `pink` | `tan` → `tan` | `tan` → `tan` | `tan` → `tan` |
| A-heldout-0-red | `red` | `pink` | `pink` | `red` → `red` | `red` → `red` | `red` → `red` |
| A-heldout-1-tan | `tan` | `blue` | `blue` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| A-heldout-1-red | `red` | `pink` | `""` | `red` → `red` | `red` → `red` | `red` → `red` |
| B-train-0-blue | `tan` | `pink` | `pink` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-train-0-pink | `tan` | `pink` | `pink` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |
| B-train-1-blue | `tan` | `blue` | `blue` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-train-1-pink | `tan` | `""`† | `blue` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |
| B-heldout-0-blue | `red` | `pink` | `pink` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-heldout-0-pink | `tan` | `pink` | `pink` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-heldout-1-blue | `tan` | `pink` | `blue` | `tan` → `tan` | `tan` → `tan` | `tan` → `tan` |
| B-heldout-1-pink | `tan` | `""`† | `pink` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |

### Free answers considered for protection

| Source | Key | Output | Admitted |
|---|---|---|---|
| cross | A-train-0-tan-box | `pink` | no |
| cross | A-train-0-tan-cup | `pink` | no |
| cross | A-train-0-red-box | `pink` | no |
| cross | A-train-0-red-cup | `pink` | no |
| cross | B-train-0-blue-box | `pink` | no |
| cross | B-train-0-blue-cup | `pink` | no |
| cross | B-train-0-pink-box | `pink` | yes |
| cross | B-train-0-pink-cup | `pink` | yes |
| cross | A-train-1-tan-hat | `blue` | no |
| cross | A-train-1-tan-pen | `blue` | no |
| cross | A-train-1-red-hat | `""` | no |
| cross | A-train-1-red-pen | `""` | no |
| cross | B-train-1-blue-hat | `blue` | yes |
| cross | B-train-1-blue-pen | `blue` | yes |
| cross | B-train-1-pink-hat | `pink` | yes |
| cross | B-train-1-pink-pen | `pink` | yes |
| preview | A-train-0-tan | `pink` | no |
| preview | A-train-0-red | `""` | no |
| preview | A-train-1-tan | `""` | no |
| preview | A-train-1-red | `""` | no |
| preview | B-train-0-blue | `pink` | no |
| preview | B-train-0-pink | `pink` | yes |
| preview | B-train-1-blue | `blue` | yes |
| preview | B-train-1-pink | `pink` | yes |

Uncompressed SHA-256 `86df024a0c9de9de27002ffb7754697aa65acfbf3f43df85c163058cf11b8920`.

## B followed by A

[Complete log](ba.jsonl.gz) · [measured source](https://github.com/GitMaxer/lane1beta/commit/0bf94ab8f981242e8fc89224013fdf843aeafefa) · seed 1877 · 1213.1 s on CPU

Training had 133/144 eventful positions and 11 missing events. The three observations yielded 8, 8, 8 complete pairs out of eight.

SWR began on NREM tick 251 at mean zonal Ado 0.38121 and ACh 0.39976. The writer made 8 apical updates.

Written in callback order — B-train-0-pink, B-train-0-blue, B-train-1-blue, B-train-1-pink.

5/5 complete free-answer panels matched the earlier run before and after the baseline update. This compares decision records across runs. All branch comparisons use a single restored NREM fork within this run.

### Which answers survived?

| Panel | A /8 | B /8 | Total /16 | Held /8 | Prior kept | Lost | Gained | Replayed back /4 | Eventless |
|---|---|---|---|---|---|---|---|---|---|
| first | 0 | 8 | 8 | 4 | – | – | – | – | 0 |
| learned | 8 | 0 | 8 | 4 | – | – | – | – | 0 |
| before | 7 | 0 | 7 | 4 | – | – | – | – | 0 |
| multi | 2 | 8 | 10 | 4 | 1 | 6 | 9 | 4 | 0 |
| multi_late | 3 | 8 | 11 | 5 | 2 | 5 | 9 | 4 | 0 |
| guard | 8 | 7 | 15 | 7 | 7 | 0 | 8 | 4 | 0 |
| guard_late | 8 | 7 | 15 | 7 | 7 | 0 | 8 | 4 | 0 |
| forecast | 8 | 7 | 15 | 7 | 7 | 0 | 8 | 4 | 0 |
| forecast_late | 8 | 7 | 15 | 7 | 7 | 0 | 8 | 4 | 0 |

| Branch | Correct at both /16 | Prior kept at both | Replayed back at both /4 | Held at both /8 | Prior answers missed at least once |
|---|---|---|---|---|---|
| multi | 10 | 1/7 | 4 | 4 | A-heldout-0-red, A-heldout-0-tan, A-heldout-1-red, A-heldout-1-tan, A-train-0-red, A-train-1-red |
| guard | 15 | 7/7 | 4 | 7 | none |
| forecast | 15 | 7/7 | 4 | 7 | none |

### Constraints checked before writing

| Free checks | Tick | Asked | Admitted | Missing events | Evaluation ticks |
|---|---|---|---|---|---|
| cross | 2320 | 16 | 8 | 0 | 129 |
| preview | 5620 | 8 | 3 | 0 | 58 |

| Source | Word and STOP positions | Protected | Below floor | Positive to non-positive | Below floor after forecast |
|---|---|---|---|---|---|
| first | 16 | 12 | 0 | 0 | 0 |
| middle | 16 | 11 | 0 | 0 | 0 |
| last | 16 | 16 | 0 | 0 | 0 |
| cross | 16 | 16 | 4 | 4 | 0 |
| preview | 6 | 6 | 1 | 1 | 0 |

| Branch | Movement | Sweeps | Protected | Below floor before | Below floor after | Skip |
|---|---|---|---|---|---|---|
| multi | 8.69165 | – | – | – | – | none |
| guard | 8.62139 | 54 | 55 | 4 | 0 | none |
| forecast | 8.62139 | 54 | 61 | 5 | 0 | none |

### Verbatim free answers

| Item | First | Both | Before | multi | guard | forecast |
|---|---|---|---|---|---|---|
| A-train-0-tan | `pink` | `tan` | `tan` | `tan` → `tan` | `tan` → `tan` | `tan` → `tan` |
| A-train-0-red | `pink` | `red` | `red` | `pink` → `pink` | `red` → `red` | `red` → `red` |
| A-train-1-tan | `pink` | `tan` | `red` | `tan` → `tan` | `tan` → `tan` | `tan` → `tan` |
| A-train-1-red | `pink` | `red` | `red` | `pink` → `pink` | `red` → `red` | `red` → `red` |
| A-heldout-0-tan | `pink` | `tan` | `tan` | `pink` → `tan` | `tan` → `tan` | `tan` → `tan` |
| A-heldout-0-red | `pink` | `red` | `red` | `pink` → `pink` | `red` → `red` | `red` → `red` |
| A-heldout-1-tan | `pink` | `tan` | `tan` | `pink` → `pink` | `tan` → `tan` | `tan` → `tan` |
| A-heldout-1-red | `pink` | `red` | `red` | `pink` → `pink` | `red` → `red` | `red` → `red` |
| B-train-0-blue | `blue` | `""` | `""` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-train-0-pink | `pink` | `red` | `red` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |
| B-train-1-blue | `blue` | `""` | `""` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-train-1-pink | `pink` | `red` | `""` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |
| B-heldout-0-blue | `blue` | `""` | `""` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-heldout-0-pink | `pink` | `tan` | `red` | `pink` → `pink` | `red` → `red` | `red` → `red` |
| B-heldout-1-blue | `blue` | `""` | `""` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-heldout-1-pink | `pink` | `tan` | `""` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |

### Free answers considered for protection

| Source | Key | Output | Admitted |
|---|---|---|---|
| cross | A-train-0-tan-box | `tan` | yes |
| cross | A-train-0-tan-cup | `tan` | yes |
| cross | A-train-0-red-box | `red` | yes |
| cross | A-train-0-red-cup | `red` | yes |
| cross | B-train-0-blue-box | `""` | no |
| cross | B-train-0-blue-cup | `""` | no |
| cross | B-train-0-pink-box | `tan` | no |
| cross | B-train-0-pink-cup | `tan` | no |
| cross | A-train-1-tan-hat | `tan` | yes |
| cross | A-train-1-tan-pen | `tan` | yes |
| cross | A-train-1-red-hat | `red` | yes |
| cross | A-train-1-red-pen | `red` | yes |
| cross | B-train-1-blue-hat | `""` | no |
| cross | B-train-1-blue-pen | `""` | no |
| cross | B-train-1-pink-hat | `tan` | no |
| cross | B-train-1-pink-pen | `""` | no |
| preview | A-train-0-tan | `tan` | yes |
| preview | A-train-0-red | `tan` | no |
| preview | A-train-1-tan | `tan` | yes |
| preview | A-train-1-red | `red` | yes |
| preview | B-train-0-blue | `""` | no |
| preview | B-train-0-pink | `""` | no |
| preview | B-train-1-blue | `""` | no |
| preview | B-train-1-pink | `""` | no |

Uncompressed SHA-256 `07690cecc220791bd96109f0cccf3a4c075f56f6f214b10567935d802558b528`.

## Reproducibility and limits

Both orders use seed 1877. These observations cannot establish general
retention under new learning or across seeds. The extra before-sleep
observations are part of the guard. There is no separate attribution of
their effect versus the constraints on earlier training states. There
is also no matched no-sleep comparison. The prediction benefit cannot
be attributed to native SWR alone.

Each complete CPU log contains source and asset hashes, free outputs,
decision receipts, the preview restoration and the final pre-sleep
rollback. See `start.source.source_checkout_sha` for the measured commit.
The inherited `reference_main` field identifies an older diagnostic.
An interrupted attempt during environment replacement is excluded.
The [offline audit](../../../tools/probes/wake/CONFLICT.md#offline-audit)
checks records and recomputes counts. Recomputing model tensors requires
a physical run.
