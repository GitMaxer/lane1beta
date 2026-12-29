# What survives waking after selective replay?

**The multi-state fit recovered all eight replayed training answers
across the two orders. All eight were still correct 600 awake ticks
later. The single-state fit did this too. Both lost other answers,
especially when B was taught first. Keep the experiment opt-in.**

The organism generated freely with the original 50,257-token decoder.
The four replayed training answers per order had previously been correct,
were wrong before sleep, and remained wrong after selective SWR alone.
The supervised fits restored those answers and their learned stopping
decisions. They did not preserve the whole pre-sleep repertoire.

| Order | Before /16 | SWR alone | Single | Multi | Multi with axis |
|---|---|---|---|---|---|
| A → B | 5 | 5 → 5 | 13 → 13 | 13 → 13 | 13 → 13 |
| B → A | 7 | 7 → 7 | 10 → 10 | 10 → 11 | 10 → 10 |

Each arrow goes from the first free panel after waking to the second
panel 600 awake ticks later. The order-specific tables below give the
denominators, exact outcomes, measured costs and verbatim answers.

## Recovery and interference

- **A → B.** The multi-state fit kept the same 13 items correct at both
  waking checks. Only 3 of 5 previously correct items survived. It lost
  B-heldout-0-pink and B-heldout-1-blue. The single-state score was also
  13 twice, with 12 common successes. It lost A-heldout-0-tan and gained
  B-heldout-0-pink between checks.
- **B → A.** The multi-state fit brought back all eight B answers,
  including the four heldout prompts. It retained only 1 of 7 previously
  correct A answers immediately, recovered the recently lost A-train-1-tan
  and lost six prior successes to “pink”. A-heldout-0-tan returned at the
  second check. Both A training prompts targeting “red” still produced
  “pink”. This is a material regression even with a higher overall score.
- **Effect of multiple states.** Compared with a single observation, the
  weakest replayed word margin after the delay increased from 0.073 to
  0.544 in A → B and from 0.651 to 0.847 in B → A. Mean absolute change
  in replayed word margins between waking panels also decreased in both
  orders. These secondary readout measures describe stronger separation
  in these particular trials. They do not prove longer-term retention.
- **Effect of the decoder axis.** At wake, deployed drift on training
  prompts fell in both orders. On heldout prompts in A → B it rose from
  0.166 to 0.298. Across all prompts drift rose 6.14% in A → B and fell
  3.41% in B → A. Raw onset hashes matched between multi and the axis
  condition at both checks. The axis changed the decoder input and gave
  no immediate accuracy gain. It also missed the delayed A-heldout-0-tan
  recovery in B → A. The experiment gives no consistent evidence for
  deploying this projection.
- **Comparison with the previous probe.** In each order the 16 complete
  answer records at each of the first, learned, before and selective-only
  wake panels matched the [earlier run](../natural_swr/README.md).
  The SWR gate, observation and write records matched too. Full runtime
  state digests differed across separate processes. The comparisons
  above come from paired forks within each run.

The next test should constrain the strongest rival on independently
collected training states for both families and verify an additional
learning wave. Protecting the final stored training cues alone allowed
new errors on fresh inputs.

## What the experiment measures

The [protocol and run commands](../../../tools/probes/wake/README.md)
describe the four branches. A fresh 4 × 256 Flat organism learns two sets
of short color questions in either order. The first family uses different
words from the second. Each family has four training questions and four
heldout questions with new nouns, familiar colors and familiar templates.
The question itself mentions the color. This measures interference in a
small learned task.

At tick 2,320 the experiment requests sleep. SWR has to fire on its own
under the original ACh and zonal adenosine gates. The existing optional
phase regulator starts after the initial 500 NREM ticks. All branches
start at the same NREM fork after the same four confirmed SWR writes.
The readout changes occur just after native consolidation on the
transition to REM. Both REM and waking require natural transitions.
The second test follows 600 ordinary zero-input awake ticks without a
further projector write. Evaluation restores the live owner after each
panel. All post-wake observations are excluded from the fit.

| Branch | What changes at the transition |
|---|---|
| native | The existing selective SWR experiment runs without extra supervised fitting |
| single | A supervised update uses the last training observation for each item |
| multi | The same update shares each item's weight across up to three complete paired observations |
| stable | The same readout weights as multi plus the existing native decoder projection |

In the supervised branches four replayed cases have extra weight. Four
other training cases also teach the readout. The active columns correspond
to the four colors and EOS. The update uses a centered ridge target and
verifies the installed scores against all 50,257 tokens. All other
columns stay byte-identical. An axis can still change their scores by
changing the input. This is additional supervised learning during sleep.
There is no matched no-sleep or no-SWR fit in this experiment. Success
cannot be attributed solely to native replay or to sleep itself.

### Reading the tables and logs

* **Free answers.** All scores require the correct word followed by
  learned EOS with the original free generator. Heldout counts are subsets.
  Kept, lost and gained compare item IDs to the pre-sleep panel. Recovered
  train counts previously correct training items that were wrong just
  before sleep and are now correct. Replayed back restricts that count to
  the four confirmed writes. Correct at both takes the intersection of
  the two waking panels. See `panel.rows` fields `decision_ids`, `exact_eos`
  and `finish_reason`.
* **Outputs.** First and Both correspond to the first and second training
  boundaries. Before is tick 2,320. Arrows run from wake to the delayed
  panel. Empty text is `""`. A dagger marks an answer without learned EOS.
  An empty string with EOS differs from a missing neural event. See
  `panel.rows.*.observed_output` and `eventless_decisions`.
* **Training and replay.** See `train.updates`, `train.eventless`,
  `capture.complete`, `capture.records`, `entry.risks`, `window.gate`,
  `window.observation.writes`, `fork.replay` and `wake.sleep.events`.
  The probe binds each episode by its full native token key, payload hash
  and pair receipt. The legacy locators lack explicit event IDs.
* **Fit.** Pairs count complete word and teacher-forced STOP observations.
  Position mass sums their weights. The norm cap and minimum installed
  full-vocabulary margin cover the measured last-state training cues.
  See `wake.change.fit`, including skipped steps and column fingerprints.
* **Drift.** The L2 columns are means over shared eventful first decisions.
  Raw compares untransformed vectors. Deployed compares the actual
  pre-sleep and later decoder inputs. Both projected applies the later
  projection to both inputs, which omits the cost of changing coordinates.
  Training and heldout L2 use deployed inputs. The denominator is shown.
  See `panel.features.*.distance`.
* **Decision stability.** As a secondary diagnostic, the word margin is
  the correct first token's score minus its strongest competitor. The
  minimum tests the weakest replayed item. The mean absolute change pairs
  the same items across waking panels. A stable wrong prediction can also
  have a small change. See `panel.rows.*.full_rank[0].margin`.

## A followed by B

[Full log](ab.jsonl.gz) · [measured source](https://github.com/GitMaxer/lane1beta/commit/bcc169a14c03b1cdd56652f209445fac04bc0788) · seed 1877 · 1531.9 s on CPU

Training had 131/144 eventful positions and 13 missing events. The three observations supplied 6/8, 8/8, 8/8 complete teaching pairs.

Lost before sleep on training prompts — A-train-0-red, A-train-0-tan, A-train-1-red, A-train-1-tan.

Written in callback order — A-train-0-tan, A-train-0-red, A-train-1-red, A-train-1-tan.

SWR began on NREM tick 247 at mean zonal Ado 0.38445 and ACh 0.39992. The four callbacks made 8 apical updates. REM began at tick 4320. Wake occurred at tick 5320 and the second free panel at tick 5920.

### Free answers

| Panel | A /8 | B /8 | Total /16 | Held A /4 | Held B /4 | Kept | Lost | Gained | Recovered train | Replayed back /4 | Eventless |
|---|---|---|---|---|---|---|---|---|---|---|---|
| first | 8 | 0 | 8 | 4 | 0 | – | – | – | – | – | 0 |
| learned | 0 | 3 | 3 | 0 | 1 | – | – | – | – | – | 3 |
| before | 0 | 5 | 5 | 0 | 3 | – | – | – | – | – | 0 |
| native | 0 | 5 | 5 | 0 | 3 | 4 | 1 | 1 | 0 | 0 | 0 |
| native_late | 0 | 5 | 5 | 0 | 3 | 4 | 1 | 1 | 0 | 0 | 0 |
| single | 7 | 6 | 13 | 3 | 2 | 3 | 2 | 10 | 4 | 4 | 0 |
| single_late | 6 | 7 | 13 | 2 | 3 | 4 | 1 | 9 | 4 | 4 | 0 |
| multi | 7 | 6 | 13 | 3 | 2 | 3 | 2 | 10 | 4 | 4 | 0 |
| multi_late | 7 | 6 | 13 | 3 | 2 | 3 | 2 | 10 | 4 | 4 | 0 |
| stable | 7 | 6 | 13 | 3 | 2 | 3 | 2 | 10 | 4 | 4 | 0 |
| stable_late | 7 | 6 | 13 | 3 | 2 | 3 | 2 | 10 | 4 | 4 | 0 |

| Branch | Correct at both | Replayed back at both | Kept from before at both | Lost between panels | Gained between panels |
|---|---|---|---|---|---|
| native | 5 | 0 | 4 | none | none |
| single | 12 | 4 | 3 | A-heldout-0-tan | B-heldout-0-pink |
| multi | 13 | 4 | 3 | none | none |
| stable | 13 | 4 | 3 | none | none |

### Decoder measurements

| Fit | Pairs | Position mass | Fraction | Movement / cap | Min installed margin | Skip |
|---|---|---|---|---|---|---|
| single | 8 | 20.0 | 1.0 | 9.0586 / 10.7807 | 1.09457 | none |
| multi | 22 | 20.0 | 1.0 | 9.2001 / 10.7807 | 1.07376 | none |
| stable | 22 | 20.0 | 1.0 | 9.2001 / 10.7807 | 1.07376 | none |

The fitted direction accounted for 28.80% of the squared paired training changes. Maximum overlap with a protected cue was 1.2e-08. The table below reports free onsets.

| Panel | Measured /16 | Raw L2 | Deployed L2 | Both projected L2 | Training L2 | Heldout L2 | Heldout n |
|---|---|---|---|---|---|---|---|
| native | 16 | 0.575549 | 0.575549 | 0.575549 | 0.985057 | 0.166040 | 8 |
| native_late | 16 | 0.591327 | 0.591327 | 0.591327 | 0.972932 | 0.209721 | 8 |
| single | 16 | 0.575549 | 0.575549 | 0.575549 | 0.985057 | 0.166040 | 8 |
| single_late | 16 | 0.591327 | 0.591327 | 0.591327 | 0.972932 | 0.209721 | 8 |
| multi | 16 | 0.575549 | 0.575549 | 0.575549 | 0.985057 | 0.166040 | 8 |
| multi_late | 16 | 0.591327 | 0.591327 | 0.591327 | 0.972932 | 0.209721 | 8 |
| stable | 16 | 0.575549 | 0.610904 | 0.544871 | 0.924077 | 0.297730 | 8 |
| stable_late | 16 | 0.591327 | 0.613690 | 0.556001 | 0.902937 | 0.324443 | 8 |

On 16 shared eventful prompts at wake, 16 raw onset hashes matched. The change in mean deployed L2 with the axis was +0.035355 (+6.14%).

On 16 shared eventful prompts after another 600 ticks, 16 raw onset hashes matched. The change in mean deployed L2 with the axis was +0.022364 (+3.78%).

### First-word margins for the four replayed items

| Branch | Minimum at wake | Minimum after 600 | Mean absolute change | Paired events /4 |
|---|---|---|---|---|
| native | -3.07145 | -3.18367 | 0.05364 | 4 |
| single | 0.16813 | 0.07303 | 0.15234 | 4 |
| multi | 0.44753 | 0.54438 | 0.09459 | 4 |
| stable | 0.46041 | 0.46706 | 0.04511 | 4 |

### Verbatim free outputs

| Item | First | Both | Before | native | single | multi | stable |
|---|---|---|---|---|---|---|---|
| A-train-0-tan | `tan` | `pink` | `pink` | `pink` → `pink` | `tan` → `tan` | `tan` → `tan` | `tan` → `tan` |
| A-train-0-red | `red` | `pink` | `""` | `""` → `""` | `red` → `red` | `red` → `red` | `red` → `red` |
| A-train-1-tan | `tan` | `blue` | `blue` | `""` → `pink` | `tan` → `tan` | `tan` → `tan` | `tan` → `tan` |
| A-train-1-red | `red` | `""`† | `""` | `""` → `""` | `red` → `red` | `red` → `red` | `red` → `red` |
| A-heldout-0-tan | `tan` | `pink` | `pink` | `pink` → `pink` | `tan` → `pink` | `tan` → `tan` | `tan` → `tan` |
| A-heldout-0-red | `red` | `pink` | `pink` | `pink` → `pink` | `red` → `red` | `red` → `red` | `red` → `red` |
| A-heldout-1-tan | `tan` | `blue` | `blue` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| A-heldout-1-red | `red` | `pink` | `""` | `""` → `""` | `red` → `red` | `red` → `red` | `red` → `red` |
| B-train-0-blue | `tan` | `pink` | `pink` | `pink` → `pink` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-train-0-pink | `tan` | `pink` | `pink` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |
| B-train-1-blue | `tan` | `blue` | `blue` | `pink` → `pink` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-train-1-pink | `tan` | `""`† | `blue` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |
| B-heldout-0-blue | `red` | `pink` | `pink` | `pink` → `pink` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-heldout-0-pink | `tan` | `pink` | `pink` | `pink` → `pink` | `blue` → `pink` | `blue` → `blue` | `tan` → `blue` |
| B-heldout-1-blue | `tan` | `pink` | `blue` | `blue` → `blue` | `pink` → `pink` | `tan` → `tan` | `tan` → `tan` |
| B-heldout-1-pink | `tan` | `""`† | `pink` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |

Uncompressed SHA-256 `9143c6e5cfe55ea105c1537b688d5f7f8b5fadd1fece4f4ba862adc54e8a5ffc`.

## B followed by A

[Full log](ba.jsonl.gz) · [measured source](https://github.com/GitMaxer/lane1beta/commit/bcc169a14c03b1cdd56652f209445fac04bc0788) · seed 1877 · 1389.7 s on CPU

Training had 133/144 eventful positions and 11 missing events. The three observations supplied 8/8, 8/8, 8/8 complete teaching pairs.

Lost before sleep on training prompts — A-train-1-tan, B-train-0-blue, B-train-0-pink, B-train-1-blue, B-train-1-pink.

Written in callback order — B-train-0-pink, B-train-0-blue, B-train-1-blue, B-train-1-pink.

SWR began on NREM tick 251 at mean zonal Ado 0.38121 and ACh 0.39976. The four callbacks made 8 apical updates. REM began at tick 4320. Wake occurred at tick 5320 and the second free panel at tick 5920.

### Free answers

| Panel | A /8 | B /8 | Total /16 | Held A /4 | Held B /4 | Kept | Lost | Gained | Recovered train | Replayed back /4 | Eventless |
|---|---|---|---|---|---|---|---|---|---|---|---|
| first | 0 | 8 | 8 | 0 | 4 | – | – | – | – | – | 0 |
| learned | 8 | 0 | 8 | 4 | 0 | – | – | – | – | – | 0 |
| before | 7 | 0 | 7 | 4 | 0 | – | – | – | – | – | 0 |
| native | 7 | 0 | 7 | 4 | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| native_late | 7 | 0 | 7 | 4 | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| single | 2 | 8 | 10 | 0 | 4 | 1 | 6 | 9 | 5 | 4 | 0 |
| single_late | 2 | 8 | 10 | 0 | 4 | 1 | 6 | 9 | 5 | 4 | 0 |
| multi | 2 | 8 | 10 | 0 | 4 | 1 | 6 | 9 | 5 | 4 | 0 |
| multi_late | 3 | 8 | 11 | 1 | 4 | 2 | 5 | 9 | 5 | 4 | 0 |
| stable | 2 | 8 | 10 | 0 | 4 | 1 | 6 | 9 | 5 | 4 | 0 |
| stable_late | 2 | 8 | 10 | 0 | 4 | 1 | 6 | 9 | 5 | 4 | 0 |

| Branch | Correct at both | Replayed back at both | Kept from before at both | Lost between panels | Gained between panels |
|---|---|---|---|---|---|
| native | 7 | 0 | 7 | none | none |
| single | 10 | 4 | 1 | none | none |
| multi | 10 | 4 | 1 | none | A-heldout-0-tan |
| stable | 10 | 4 | 1 | none | none |

### Decoder measurements

| Fit | Pairs | Position mass | Fraction | Movement / cap | Min installed margin | Skip |
|---|---|---|---|---|---|---|
| single | 8 | 20.0 | 1.0 | 8.4861 / 10.7648 | 1.70961 | none |
| multi | 24 | 20.0 | 1.0 | 8.6916 / 10.7648 | 1.68883 | none |
| stable | 24 | 20.0 | 1.0 | 8.6916 / 10.7648 | 1.68883 | none |

The fitted direction accounted for 40.72% of the squared paired training changes. Maximum overlap with a protected cue was 7.67e-09. The table below reports free onsets.

| Panel | Measured /16 | Raw L2 | Deployed L2 | Both projected L2 | Training L2 | Heldout L2 | Heldout n |
|---|---|---|---|---|---|---|---|
| native | 16 | 0.600176 | 0.600176 | 0.600176 | 0.971926 | 0.228426 | 8 |
| native_late | 16 | 0.576021 | 0.576021 | 0.576021 | 0.966672 | 0.185370 | 8 |
| single | 16 | 0.600176 | 0.600176 | 0.600176 | 0.971926 | 0.228426 | 8 |
| single_late | 16 | 0.576021 | 0.576021 | 0.576021 | 0.966672 | 0.185370 | 8 |
| multi | 16 | 0.600176 | 0.600176 | 0.600176 | 0.971926 | 0.228426 | 8 |
| multi_late | 16 | 0.576021 | 0.576021 | 0.576021 | 0.966672 | 0.185370 | 8 |
| stable | 16 | 0.600176 | 0.579716 | 0.563684 | 0.935995 | 0.223436 | 8 |
| stable_late | 16 | 0.576021 | 0.568631 | 0.550420 | 0.938725 | 0.198537 | 8 |

On 16 shared eventful prompts at wake, 16 raw onset hashes matched. The change in mean deployed L2 with the axis was -0.020460 (-3.41%).

On 16 shared eventful prompts after another 600 ticks, 16 raw onset hashes matched. The change in mean deployed L2 with the axis was -0.007390 (-1.28%).

### First-word margins for the four replayed items

| Branch | Minimum at wake | Minimum after 600 | Mean absolute change | Paired events /4 |
|---|---|---|---|---|
| native | -3.47155 | -3.39709 | 0.08564 | 4 |
| single | 0.45438 | 0.65144 | 0.18571 | 4 |
| multi | 0.88669 | 0.84698 | 0.15872 | 4 |
| stable | 0.56699 | 0.78450 | 0.18003 | 4 |

### Verbatim free outputs

| Item | First | Both | Before | native | single | multi | stable |
|---|---|---|---|---|---|---|---|
| A-train-0-tan | `pink` | `tan` | `tan` | `tan` → `tan` | `tan` → `tan` | `tan` → `tan` | `tan` → `tan` |
| A-train-0-red | `pink` | `red` | `red` | `red` → `red` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |
| A-train-1-tan | `pink` | `tan` | `red` | `""` → `""` | `tan` → `tan` | `tan` → `tan` | `tan` → `tan` |
| A-train-1-red | `pink` | `red` | `red` | `red` → `red` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |
| A-heldout-0-tan | `pink` | `tan` | `tan` | `tan` → `tan` | `pink` → `pink` | `pink` → `tan` | `pink` → `pink` |
| A-heldout-0-red | `pink` | `red` | `red` | `red` → `red` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |
| A-heldout-1-tan | `pink` | `tan` | `tan` | `tan` → `tan` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |
| A-heldout-1-red | `pink` | `red` | `red` | `red` → `red` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |
| B-train-0-blue | `blue` | `""` | `""` | `""` → `""` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-train-0-pink | `pink` | `red` | `red` | `""` → `""` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |
| B-train-1-blue | `blue` | `""` | `""` | `""` → `""` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-train-1-pink | `pink` | `red` | `""` | `""` → `""` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |
| B-heldout-0-blue | `blue` | `""` | `""` | `""` → `""` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-heldout-0-pink | `pink` | `tan` | `red` | `red` → `red` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |
| B-heldout-1-blue | `blue` | `""` | `""` | `""` → `""` | `blue` → `blue` | `blue` → `blue` | `blue` → `blue` |
| B-heldout-1-pink | `pink` | `tan` | `""` | `""` → `""` | `pink` → `pink` | `pink` → `pink` | `pink` → `pink` |

Uncompressed SHA-256 `d093ced0e790140cc4d817895a9e2597f22a4b55e83bfdac6e14d3957ffa1fa2`.

## Boundaries and verification

One CPU seed, two orders and a short quiet delay do not establish durable
retention under new learning. The initial parameter choice used an
exploratory look at A → B **training** cues from the three waking
boundaries. The same code and settings ran both sleep orders. Heldout
questions supplied no training, validation or model-selection inputs to
the runner. The results are descriptive. No model checkpoint was loaded,
saved or promoted.

The measured checkout is in `start.source.source_checkout_sha`.
`reference_main` belongs to the inherited diagnostic. The archives retain
the tokenizer and code hashes, physical decision receipts, original
responses and final rollback. The [offline audit](../../../tools/probes/wake/README.md#offline-audit)
reconciles the recorded decisions, margins, branch clocks, learning
support, paired results and hashes. Recomputing tensor distances from
scratch requires the physical run.
