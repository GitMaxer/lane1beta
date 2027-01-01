# Endogenous SWR and selective replay in Flat

**SWR fired in both delayed sleep windows. The selective policy wrote
eight lost training episodes across eight slots and restored zero of
those eight answers on waking. Keep this policy experimental.**

The organism entered NREM on request. The SWR gate opened on its own at
physical NREM ticks 247 and 251, before any metabolic intervention.
Immediate sleep after training gave zero eligible ticks out of 500 in
each order. After SWR, the unregulated control was still in NREM at the
4,096-tick limit in both runs. With the optional phase regulator enabled
after tick 500, REM began at tick 2,000 and waking occurred at tick 3,000
of sleep. No forced wake or threshold changes were used.

| Training order | Correct before sleep /16 | Native sampling /16 | Selective /16 | Native + fit /16 | Selective + fit /16 |
|---|---|---|---|---|---|
| A → B | 5 | 6 | 5 | 7 | 5 |
| B → A | 7 | 8 | 7 | 7 | 6 |

The first family initially scored 8/8 in both orders. It fell to 0/8 after
the second family and stayed at 0/8 in **every** waking branch. Native
sampling recovered one newly lost second-family item in B → A. Selective
sampling lost B-train-1-blue and gained B-train-1-pink in A → B. The
additional selective fit lost A-train-1-red in B → A.

The supervised fit improved the stored first-word margin for all eight
selectively written items. Three crossed zero. On fresh queries after
waking, all eight word margins remained negative, even though fitting
improved each versus its paired unfitted control. The first-decision
feature digest changed for all eight. This localizes a mismatch between
saved-cue scores and live recall. It does not establish a unique cause.
The next experiment should test whether a readout update transfers
across independently collected waking states before increasing its dose.

## Was replay targeted?

The two policies have the same four slots per order. The middle columns
integrate over **every** supported start and its actual forward or reverse
window. The last column describes the specific draw in each run.

| Order | Sampling | Expected lost items per 4 slots | Probability all 4 are lost | Lost items in the draw |
|---|---|---|---|---|
| A → B | Native | 2.798 | 43.18% | 0 |
| A → B | Selective | 4.000 | 100% | 4 |
| B → A | Native | 2.984 | 43.89% | 1 |
| B → A | Selective | 4.000 | 100% | 4 |

For a start with probability `p` and `n` previously correct, now incorrect
training items in its window, the expectation sums `p × n`. The probability
sums `p` where `n = 4`. See the audit's `bouts.*.expected_forgotten` and
`all_forgotten_probability`. The native draw in both orders happened to
choose the most recent family. It can also choose the first family.

A → B had four lost and two weakening training items. Two other items had
no earlier correct answer at a scored post-training boundary. B → A had
five lost and three weakening items. All four B items fit in one high-risk
window, leaving the newly lost A-train-1-tan outside that window. In both
orders the policy spent all four slots on outright losses. These runs
demonstrate the detection of weaker margins, but cannot demonstrate an
improvement from rehearsing a still-correct item.

Across six training waves, A → B had 131 token updates and 13 eventless
positions out of 144. B → A had 133 updates and 11 eventless positions.
Training dose was fixed by time and examples. See `train.updates` and
`train.eventless`.

## How to read the measurements

The [protocol](../../../tools/probes/swr/README.md) fixes the dose and branches.
Each run starts from a fresh Flat organism with 4 × 256 cortical units and
Coincidence SLL. Each family has four training and four heldout prompts that
ask for the color mentioned in the prompt. The heldout set changes the nouns
and reuses the same templates and colors. This is a narrow interference test.

* **Gate.** Sleep entry is explicitly requested at tick 720 and, after
  rollback and 1,600 additional awake ticks, at tick 2,320. The first 500
  NREM ticks in each comparison use stock physiology. A qualifying SWR needs
  mean zonal adenosine ≥ 0.35 and ACh ≤ 0.40 on a physical tick. Global
  sleep pressure is a different signal. See `early.gate`, `rest.samples`,
  `window.gate` and `window.observation.at`.
* **Selection.** The observer uses actual earlier correct training responses
  and current free answers. It gives maximum risk to a lost word or STOP,
  graded risk to declining margins and zero to never-acquired items. Heldout
  prompts are excluded. Expected risk averages over the logged start
  distribution. Observed risk averages over the four callbacks in a single
  draw. Selection directly optimizes this diagnostic. See `memory.risks`
  and `window.observation.{bank,plan,writes}`.
* **Writes.** L1 movement sums the absolute apical weight changes at each
  callback. The content margin averages target minus best alternative over
  the written items in the active apical vocabulary. Native locators report
  `legacy_or_missing` for event provenance. The experiment binds the full
  token key and payload hash at runtime and checks the pair ID and terminal
  receipt. These bindings do not supply a missing event ID.
* **Recovery.** The unregulated continuation runs once per order from the
  native post-window state. All four scored branches enable the existing
  optional SCCO phase regulator only after the 500-tick measurement window.
  The regulator affects cortical dynamics and replay eligibility. Wake
  still requires a real phase transition. See `recovery_control`, `nrem`
  and `wake.sleep.{events,state,sws_l1}`.
* **Answers.** The order of panels is first family, both families, then
  `before` at delayed sleep entry. Each subsequent row is an independent
  continuation. `native` uses the original SWR sampling and `selective`
  uses the risk-conditioned sampling. Both include ordinary sleep processes.
  The suffix `_transfer` means an additional supervised projector fit at the
  NREM → REM boundary, using previously collected training cues for confirmed
  writes. This costs extra computation outside the sleep clock.
* **Scoring.** Exact means the target word immediately followed by learned
  EOS under free generation across 50,257 tokens. Heldout counts are subsets
  of the totals. Kept, lost and gained compare item IDs to `before`.
  Recovered train counts only training items previously correct and lost
  before sleep. Eventless counts prompts with a `no_mesh_event` decision.
  An empty answer can also be immediate EOS. See `panel.rows` fields
  `decision_ids`, `finish_reason`, `exact_eos` and `observed_output`.
* **Stored versus live cues.** A positive first-word margin puts the
  target ahead of its strongest competitor. The stored-cue column uses
  the installed weights on the pre-sleep feature vector. The awake columns
  use fresh free generation. Cue equality compares the first decision's
  feature digest. A different digest alone gives no measure of distance.
  See `wake.change.transfer`, `memory.observations` and `panel.rows.*.full_rank`.

## A followed by B

[Complete log](ab.jsonl.gz) · [measured source](https://github.com/GitMaxer/lane1beta/commit/fd0050089e90506807f331e3ffa1d28c5025a340) · seed 1877 · 1196.4 s on CPU

The early 500-tick window reached peak mean zonal Ado 0.25821 with 0 jointly eligible ticks. After the additional waking interval, SWR started at NREM tick 247.

| Boundary | Tick | Phase | Ado | ACh | ATP |
|---|---|---|---|---|---|
| Last lesson | 720 | awake | 0.21846 | 0.74056 | 0.88367 |
| Delayed sleep entry | 2320 | awake | 0.39660 | 0.76124 | 0.77210 |
| First SWR | 2567 | nrem | 0.38445 | 0.39992 | 0.77706 |
| End of initial window | 2820 | nrem | 0.37286 | 0.37744 | 0.78217 |
| Unregulated end | 6416 | nrem | 0.35967 | 0.39978 | 0.78218 |
| Regulated end | 5320 | awake | 0.27483 | 0.75851 | 0.83939 |

### Which memories were written?

| Policy | Sequence in callback order | Lost items replayed | Expected risk | Observed risk | Apical updates | L1 movement | Content margin before → after |
|---|---|---|---|---|---|---|---|
| native | B-train-0-pink, B-train-0-blue, B-train-1-blue, B-train-1-pink | 0/4 | 0.70911 | 0.03454 | 8 | 3.51084 | 0.00000 → 0.01038 |
| selective | A-train-0-tan, A-train-0-red, A-train-1-red, A-train-1-tan | 4/4 | 1.00000 | 1.00000 | 8 | 3.53382 | 0.00000 → 0.01250 |

Items with prior exact recall and later loss on training prompts are A-train-0-red, A-train-0-tan, A-train-1-red, A-train-1-tan.

### Free generation

| Condition | A /8 | B /8 | Total /16 | Held A /4 | Held B /4 | Prior kept | Lost | Gained | Recovered train | Eventless |
|---|---|---|---|---|---|---|---|---|---|---|
| first | 8 | 0 | 8 | 4 | 0 | – | – | – | – | 0 |
| learned | 0 | 3 | 3 | 0 | 1 | – | – | – | – | 3 |
| before | 0 | 5 | 5 | 0 | 3 | – | – | – | – | 0 |
| native | 0 | 6 | 6 | 0 | 3 | 5 | 0 | 1 | 0 | 0 |
| native_transfer | 0 | 7 | 7 | 0 | 3 | 4 | 1 | 3 | 0 | 0 |
| selective | 0 | 5 | 5 | 0 | 3 | 4 | 1 | 1 | 0 | 0 |
| selective_transfer | 0 | 5 | 5 | 0 | 3 | 4 | 1 | 1 | 0 | 0 |

### Readout transfer checks

| Condition | Pairs admitted | Protected positions | Step fraction | Movement / cap | Skip |
|---|---|---|---|---|---|
| native_transfer | 4 | 10 | 1.0 | 4.5236 / 6.0061 | none |
| selective_transfer | 4 | 10 | 0.25 | 1.2074 / 5.8352 | none |

| Item in selective fit | Prior word margin | Fit on stored cue | Awake without fit | Awake with fit | Same cue after sleep |
|---|---|---|---|---|---|
| A-train-0-tan | -2.12955 | -0.75079 | -3.07145 | -1.73273 | no |
| A-train-0-red | -0.71214 | 0.53211 | -2.34507 | -1.40396 | no |
| A-train-1-tan | -1.56043 | -0.19944 | -2.61139 | -1.41843 | no |
| A-train-1-red | -0.52306 | 0.71387 | -2.07869 | -1.09555 | no |

### Verbatim outputs

Each cell contains the recorded text. Empty strings are written as `""`. A dagger marks an answer without learned EOS. Consult the decision ledger for the stop reason.

| Item | first | learned | before | native | selective | native_transfer | selective_transfer |
|---|---|---|---|---|---|---|---|
| A-train-0-tan | `tan` | `pink` | `pink` | `pink` | `pink` | `pink` | `pink` |
| A-train-0-red | `red` | `pink` | `""` | `pink` | `""` | `pink` | `""` |
| A-train-1-tan | `tan` | `blue` | `blue` | `pink` | `""` | `pink` | `""` |
| A-train-1-red | `red` | `""`† | `""` | `""` | `""` | `pink` | `""` |
| A-heldout-0-tan | `tan` | `pink` | `pink` | `pink` | `pink` | `pink` | `pink` |
| A-heldout-0-red | `red` | `pink` | `pink` | `pink` | `pink` | `pink` | `""` |
| A-heldout-1-tan | `tan` | `blue` | `blue` | `blue` | `blue` | `blue` | `blue` |
| A-heldout-1-red | `red` | `pink` | `""` | `""` | `""` | `pink` | `""` |
| B-train-0-blue | `tan` | `pink` | `pink` | `pink` | `pink` | `blue` | `pink` |
| B-train-0-pink | `tan` | `pink` | `pink` | `pink` | `pink` | `pink` | `pink` |
| B-train-1-blue | `tan` | `blue` | `blue` | `blue` | `pink` | `blue` | `pink` |
| B-train-1-pink | `tan` | `""`† | `blue` | `pink` | `pink` | `pink` | `pink` |
| B-heldout-0-blue | `red` | `pink` | `pink` | `pink` | `pink` | `blue` | `pink` |
| B-heldout-0-pink | `tan` | `pink` | `pink` | `pink` | `pink` | `pink` | `pink` |
| B-heldout-1-blue | `tan` | `pink` | `blue` | `blue` | `blue` | `pink` | `blue` |
| B-heldout-1-pink | `tan` | `""`† | `pink` | `pink` | `pink` | `pink` | `pink` |

Uncompressed SHA-256 `c1aaef7cacf015051d0e879d5876077d31cd5fbe738b374def9fe495e8eff4c2`.

## B followed by A

[Complete log](ba.jsonl.gz) · [measured source](https://github.com/GitMaxer/lane1beta/commit/fd0050089e90506807f331e3ffa1d28c5025a340) · seed 1877 · 1243.3 s on CPU

The early 500-tick window reached peak mean zonal Ado 0.25334 with 0 jointly eligible ticks. After the additional waking interval, SWR started at NREM tick 251.

| Boundary | Tick | Phase | Ado | ACh | ATP |
|---|---|---|---|---|---|
| Last lesson | 720 | awake | 0.21815 | 0.73929 | 0.88384 |
| Delayed sleep entry | 2320 | awake | 0.39260 | 0.76492 | 0.77483 |
| First SWR | 2571 | nrem | 0.38121 | 0.39976 | 0.77927 |
| End of initial window | 2820 | nrem | 0.37261 | 0.37807 | 0.78255 |
| Unregulated end | 6416 | nrem | 0.36129 | 0.39978 | 0.78115 |
| Regulated end | 5320 | awake | 0.27871 | 0.75812 | 0.83682 |

### Which memories were written?

| Policy | Sequence in callback order | Lost items replayed | Expected risk | Observed risk | Apical updates | L1 movement | Content margin before → after |
|---|---|---|---|---|---|---|---|
| native | A-train-0-tan, A-train-0-red, A-train-1-red, A-train-1-tan | 1/5 | 0.81564 | 0.39512 | 8 | 3.44334 | 0.00000 → 0.01211 |
| selective | B-train-0-pink, B-train-0-blue, B-train-1-blue, B-train-1-pink | 4/5 | 1.00000 | 1.00000 | 8 | 3.37037 | 0.00000 → 0.02096 |

Items with prior exact recall and later loss on training prompts are A-train-1-tan, B-train-0-blue, B-train-0-pink, B-train-1-blue, B-train-1-pink.

### Free generation

| Condition | A /8 | B /8 | Total /16 | Held A /4 | Held B /4 | Prior kept | Lost | Gained | Recovered train | Eventless |
|---|---|---|---|---|---|---|---|---|---|---|
| first | 0 | 8 | 8 | 0 | 4 | – | – | – | – | 0 |
| learned | 8 | 0 | 8 | 4 | 0 | – | – | – | – | 0 |
| before | 7 | 0 | 7 | 4 | 0 | – | – | – | – | 0 |
| native | 8 | 0 | 8 | 4 | 0 | 7 | 0 | 1 | 1 | 0 |
| native_transfer | 7 | 0 | 7 | 4 | 0 | 6 | 1 | 1 | 1 | 0 |
| selective | 7 | 0 | 7 | 4 | 0 | 7 | 0 | 0 | 0 | 0 |
| selective_transfer | 6 | 0 | 6 | 4 | 0 | 6 | 1 | 0 | 0 | 0 |

### Readout transfer checks

| Condition | Pairs admitted | Protected positions | Step fraction | Movement / cap | Skip |
|---|---|---|---|---|---|
| native_transfer | 4 | 11 | 1.0 | 4.4425 / 6.0150 | none |
| selective_transfer | 4 | 11 | 0.25 | 1.2321 / 5.8285 | none |

| Item in selective fit | Prior word margin | Fit on stored cue | Awake without fit | Awake with fit | Same cue after sleep |
|---|---|---|---|---|---|
| B-train-0-blue | -1.28726 | -0.04044 | -2.52581 | -1.58123 | no |
| B-train-0-pink | -2.37910 | -0.91517 | -3.36846 | -2.07551 | no |
| B-train-1-blue | -0.77870 | 0.34881 | -2.24562 | -1.37239 | no |
| B-train-1-pink | -2.40401 | -0.95938 | -3.47155 | -2.20115 | no |

### Verbatim outputs

Each cell contains the recorded text. Empty strings are written as `""`. A dagger marks an answer without learned EOS. Consult the decision ledger for the stop reason.

| Item | first | learned | before | native | selective | native_transfer | selective_transfer |
|---|---|---|---|---|---|---|---|
| A-train-0-tan | `pink` | `tan` | `tan` | `tan` | `tan` | `tan` | `tan` |
| A-train-0-red | `pink` | `red` | `red` | `red` | `red` | `red` | `red` |
| A-train-1-tan | `pink` | `tan` | `red` | `tan` | `""` | `tan` | `""` |
| A-train-1-red | `pink` | `red` | `red` | `red` | `red` | `tan` | `""` |
| A-heldout-0-tan | `pink` | `tan` | `tan` | `tan` | `tan` | `tan` | `tan` |
| A-heldout-0-red | `pink` | `red` | `red` | `red` | `red` | `red` | `red` |
| A-heldout-1-tan | `pink` | `tan` | `tan` | `tan` | `tan` | `tan` | `tan` |
| A-heldout-1-red | `pink` | `red` | `red` | `red` | `red` | `red` | `red` |
| B-train-0-blue | `blue` | `""` | `""` | `""` | `""` | `tan` | `""` |
| B-train-0-pink | `pink` | `red` | `red` | `tan` | `""` | `tan` | `""` |
| B-train-1-blue | `blue` | `""` | `""` | `""` | `""` | `""` | `""` |
| B-train-1-pink | `pink` | `red` | `""` | `""` | `""` | `tan` | `""` |
| B-heldout-0-blue | `blue` | `""` | `""` | `""` | `""` | `red` | `""` |
| B-heldout-0-pink | `pink` | `tan` | `red` | `red` | `red` | `red` | `red` |
| B-heldout-1-blue | `blue` | `""` | `""` | `""` | `""` | `red` | `""` |
| B-heldout-1-pink | `pink` | `tan` | `""` | `""` | `""` | `tan` | `""` |

Uncompressed SHA-256 `57654ca8135770ab71ad852021eb22de452e9fa2304d672473cf1c0cf3f7d2ab`.

## Reproduction and limits

Both logs include the BPE asset hashes, source identity, actual token
decisions, physical ticks and rollback fingerprints. The inherited
`source.reference_main` field identifies the older shared diagnostic.
`source.source_checkout_sha` identifies the measured code. Use the
[run commands and offline audit](../../../tools/probes/swr/README.md#run)
from the repository root. Later changes to the verifier, tests and report
do not modify the four measured SWR modules.

The two orders share one seed. They are paired diagnostics, with no
estimate of between-seed variation. The early control tests admission
only. A single native draw cannot estimate the average efficacy of the
original lottery. There is no matched no-SWR wake comparison, so neither
total sleep benefit nor the isolated causal effect of the apical weights
can be inferred. No checkpoint was loaded, saved or promoted.
