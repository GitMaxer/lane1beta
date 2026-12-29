# What survived three lessons and three nights?

On the carried path the number of correct answers grew from **8 to 14 to 19** as the panel grew from 8 to 16 to 24 questions. After 600 additional awake ticks the score was **18/24**, including 11/12 training questions and 7/12 heldout questions. The oldest family lost half its original answers. The newest family retained seven of eight. This single run demonstrates partial accumulation with supervised rehearsal.

| Evaluation | A | B | C | Previously correct answers retained from the preceding wake |
|---|---|---|---|---|
| First wake | 8/8 | — | — | — |
| Second wake | 6/8 | 8/8 | — | 6/8 |
| Third wake | 4/8 | 7/8 | 8/8 | 11/14 |
| 600 awake ticks later | 4/8 | 7/8 | 7/8 | 18/19 |

## What worked and what failed

* **Acquisition was fragile.** Before exposure, each new family scored 0/8. Immediately after its ordinary training waves, B scored 0/4 with three early stops and one silent onset. C scored 0/4 with four early stops. The optional waking intervention used training traces already collected. With it, pre-sleep B and C scored 9/16 and 16/24 across all seen questions, compared with 1/16 and 0/24 in the earlier run without it. The two runs share initial state, training observations and free responses through B acquisition. Full runtime digests subsequently differ. This comparison across runs is descriptive.
* **The third night exposed a recovery problem.** A scheduling pilot with at least 600 awake ticks per lesson stalled in NREM on night three. In the first logged run, a shorter adenosine-based wait still left the third night incomplete. The next run tried costed calcium clearance. After the shared prefix, mean ATP fell from 0.78325 to 0.74187 by the 4,096-tick limit. Both interrupted runs have two completed nights.
* **Reducing sleep excitation allowed wake.** The last two runs matched on 132 free answers through the third pre-sleep test, fork physiology, projector hashes and replay choices. Their full runtime hashes differ. In the completed run only night three needed attenuation. The controller reduced ordinary sleep conductance and target-rate multipliers to a quarter of the phase-regulated values. Native REM and wake occurred within 3,329 sleep ticks. Mean wake ATP reached 0.85512 and the fallback was unused. The original 0.8 ATP threshold and 4,096-tick budget held.
* **More history did not always help.** From the same third-night fork, native sleep scored 17/24, latest-only fitting 20/24 and history fitting 19/24. For `A-train-1-red` the proposed word margin on the latest training cue was −0.15 with history and +0.72 with the latest pair alone. The older two margins were positive. The protection floor was zero on the latest word, so the update could pass and still answer “gold”. The delayed read was collected on the history branch only. These data do not determine which fit would retain more answers later.
* **Interference remained asymmetric.** Every delayed error was a wrong color. Five of six errors answered “gold”. Only one delayed miss came from a training prompt. The three overnight history fits passed the margin checks without needing corrective projection. Stored-cue checks alone did not guarantee free recall.

## What is measured

[Protocol and reproduction](../../../tools/probes/cycles/README.md) · [runner](../../../tools/probes/cycles/run.py) · [reader](../../../tools/probes/cycles/audit.py)

A fresh CPU Flat organism learns A (tan, red), B (blue, pink) and C (green, gold). Each family has four training questions and four heldout questions. The noun changes while the same two short templates and explicit color words are reused. The model generates freely over 50,257 tokens. Only the exact color word followed by learned STOP counts. These figures measure extraction and transfer across nouns on one seed and order. They do not establish open-domain recall, long-term stability or a general solution to catastrophic forgetting.

Each lesson adds four native training episodes. A supervised readout update may revisit earlier training cues and uses four extra labelled shared-context variants per lesson. The waking correction adds no new prompts and uses uniform mass. A missing event cannot supply a memory. Heldout prompts and control rollouts never enter the intervention. Storage is bounded per key and grows with the number of training items. Feature bytes below exclude metadata, the native episode ledger and temporary evaluation snapshots.

One carried path runs through the three lessons. On each night a fork precedes the natural REM transition. **Native** keeps selective SWR, native sleep and the same recovery controller but omits that night's supervised readout update. **Latest only** gives the fit the latest complete example of each key, including shared variants. **History** uses up to three observations per key under the same total mass and carries its weights to the next day. Controls share all preceding interventions. Each comparison isolates one night conditional on earlier updates. Only the history path receives the delayed test.

All sleep opportunities are scheduled. SWR admission uses measured chemistry, the start probabilities are risk-conditioned and the window width and direction are native. The extra fit uses all covered training anchors, so a regained answer cannot be attributed to SWR alone. Sleep phase transitions after admission are physiological. The settings are experimental engineering choices.

### Reading the evidence

Each gzip contains one JSON object per line. The key in the verbatim tables identifies the header's `cases` entry. The tables use `panel.rows` and `protection.rows` with `observed_output`, `decision_ids`, `finish_reason` and `exact_eos`. Bold answers passed both decisions. EOS, silent and limit mark learned STOP, missing mesh event and token budget respectively. An em dash marks an unasked question. JSON escaping preserves whitespace and special characters.

Training dose comes from `train.updates` and `train.eventless`. Teacher coverage uses `capture.complete` over `capture.records`. SWR and recovery use `entry`, `window.observation`, `fork` and `wake.sleep`. Feature identities and update certificates are in `day.fit` and `wake.change.fit`. Each continued lesson must match the preceding `carry.owner`. Only a full trajectory has a delayed panel and `complete.restored`. The two incomplete logs have their own prefix checker. Neither contributes a third morning to the totals.

The logs contain no neural weights or checkpoints. All three measured runs used one CPU thread in Linux with an RSS watchdog at 4.35 GiB and a 5,200-second limit per run. Heavy runs were serialized. The project's Windows Job Object launcher is platform-specific.
## ABC with waking correction

[Raw log](continued.jsonl.gz) · [measured source](https://github.com/GitMaxer/lane1beta/commit/a4fe3eef2f38573b91dc6885fbe902a74714eeac) · seed 1877 · last recorded event at 1931.1 s on CPU

SHA-256 of the compressed log `838285f5802b745d1d04205a65b40d938b8bf59dd5618c5b122ade6e2565db30`

| Lesson | Read | All | Train | Heldout | Older | New | Kept from previous morning |
|---|---|---|---|---|---|---|---|
| A | Before sleep | 8/8 | 4/4 | 4/4 | — | 8/8 | — |
| A | Native wake | 8/8 | 4/4 | 4/4 | — | 8/8 | — |
| A | History wake | 8/8 | 4/4 | 4/4 | — | 8/8 | — |
| B | Before sleep | 9/16 | 4/8 | 5/8 | 3/8 | 6/8 | 3/8 |
| B | Native wake | 11/16 | 6/8 | 5/8 | 5/8 | 6/8 | 5/8 |
| B | History wake | 14/16 | 8/8 | 6/8 | 6/8 | 8/8 | 6/8 |
| C | Before sleep | 16/24 | 10/12 | 6/12 | 9/16 | 7/8 | 9/14 |
| C | Native wake | 17/24 | 11/12 | 6/12 | 10/16 | 7/8 | 10/14 |
| C | Latest only | 20/24 | 12/12 | 8/12 | 12/16 | 8/8 | 12/14 |
| C | History wake | 19/24 | 11/12 | 8/12 | 11/16 | 8/8 | 11/14 |
| C | +600 ticks | 18/24 | 11/12 | 7/12 | 11/16 | 7/8 | 11/14 |

| Lesson | Train before exposure | After waves | Before sleep | Own wake | Last delay train | Last delay heldout |
|---|---|---|---|---|---|---|
| A | 0/4 | 4/4 | 4/4 | 4/4 | 3/4 | 1/4 |
| B | 0/4 | 0/4 | 3/4 | 4/4 | 4/4 | 3/4 |
| C | 0/4 | 0/4 | 4/4 | 4/4 | 4/4 | 3/4 |

| Lesson | Early EOS / 4 | Skip | Daytime movement | Position mass |
|---|---|---|---|---|
| A | 0 | no_early_stop | — | — |
| B | 3 | — | 5.5451 | 22.0 |
| C | 4 | — | 8.4033 | 40.0 |

### Continuity and replay

| Lesson | Entry tick | Events | Teacher pairs | Sleep tick | Episodes | SWR tick in NREM | Ado / ACh | Apical writes | Wake tick |
|---|---|---|---|---|---|---|---|---|---|
| A | 0 | 69/72 | 4/4 | 2260 | 4 | 255 | 0.382061 / 0.399754 | 8 | 5260 |
| B | 5260 | 53/72 | 11/12 | 5820 | 8 | 384 | 0.388444 / 0.399949 | 8 | 8820 |
| C | 8820 | 47/72 | 10/10 | 9280 | 12 | 421 | 0.417109 / 0.399974 | 8 | 12609 |

At the fork the mean ATP was 0.82892. The remaining sleep used `phase` (0 adjusted ticks, 1001 unmodified). Mean wake ATP was 0.83473.

**A** replayed A-train-0-tan, A-train-0-red, A-train-1-red, A-train-1-tan. No replayed item met the prior-loss criterion. 12 pairs, 49,536 feature bytes before sleep. Projector movement 5.8782, 0 projection sweeps, skip none.

Lost from the preceding morning — none.

At the fork the mean ATP was 0.81223. The remaining sleep used `phase` (0 adjusted ticks, 1001 unmodified). Mean wake ATP was 0.81086.

**B** replayed A-train-0-tan, A-train-0-red, A-train-1-red, A-train-1-tan. 3/3 previously correct and now lost replayed prompts were correct at wake. 27 pairs, 111,456 feature bytes before sleep. Projector movement 7.2437, 0 projection sweeps, skip none.

Lost from the preceding morning — A-heldout-0-tan, A-heldout-1-tan.

At the fork the mean ATP was 0.78325. The remaining sleep used `attenuate` (1329 adjusted ticks, 1 unmodified). Mean wake ATP was 0.85512.

**C** replayed A-train-0-tan, A-train-0-red, A-train-1-red, A-train-1-tan. 1/2 previously correct and now lost replayed prompts were correct at wake. 44 pairs, 181,632 feature bytes before sleep. Projector movement 6.9502, 0 projection sweeps, skip none.

Lost from the preceding morning — A-heldout-1-red, A-train-1-red, B-heldout-0-pink.

Lost between the final wake and delayed evaluation — C-heldout-1-green.

### Verbatim free answers

#### Lesson A

| Prompt | baseline | acquired | pre | native | history |
|---|---|---|---|---|---|
| A-train-0-tan | `"Pope suggests Choice"` limit | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** |
| A-train-0-red | `"Pope philrite"` limit | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| A-train-1-tan | `"wide Gregg beck"` limit | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** |
| A-train-1-red | `"cius noteworthy Holding"` limit | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| A-heldout-0-tan | `"patentede TYPE"` limit | — | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** |
| A-heldout-0-red | `"dumpsTF Shame"` limit | — | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| A-heldout-1-tan | `"wideノ Riv"` limit | — | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** |
| A-heldout-1-red | `"wide sequest heading"` limit | — | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |

#### Lesson B

| Prompt | baseline | acquired | pre | native | history |
|---|---|---|---|---|---|
| A-train-0-tan | — | — | `"pink"` EOS | `"pink"` EOS | **`"tan"` EOS** |
| A-train-0-red | — | — | `"pink"` EOS | **`"red"` EOS** | **`"red"` EOS** |
| A-train-1-tan | — | — | `"pink"` EOS | **`"tan"` EOS** | **`"tan"` EOS** |
| A-train-1-red | — | — | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| B-train-0-blue | `"red"` EOS | `""` silent | `"pink"` EOS | `"pink"` EOS | **`"blue"` EOS** |
| B-train-0-pink | `"tan"` EOS | `""` EOS | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** |
| B-train-1-blue | `"tan"` EOS | `""` EOS | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** |
| B-train-1-pink | `"tan"` EOS | `""` EOS | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** |
| A-heldout-0-tan | — | — | `"pink"` EOS | `"pink"` EOS | `"pink"` EOS |
| A-heldout-0-red | — | — | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| A-heldout-1-tan | — | — | `"blue"` EOS | `"blue"` EOS | `"blue"` EOS |
| A-heldout-1-red | — | — | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| B-heldout-0-blue | `"red"` EOS | — | `"pink"` EOS | `"pink"` EOS | **`"blue"` EOS** |
| B-heldout-0-pink | `"tan"` EOS | — | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** |
| B-heldout-1-blue | `"tan"` EOS | — | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** |
| B-heldout-1-pink | `"tan"` EOS | — | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** |

#### Lesson C

| Prompt | baseline | acquired | pre | native | recent | history | late |
|---|---|---|---|---|---|---|---|
| A-train-0-tan | — | — | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** |
| A-train-0-red | — | — | `"gold"` EOS | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| A-train-1-tan | — | — | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** |
| A-train-1-red | — | — | `"gold"` EOS | `"gold"` EOS | **`"red"` EOS** | `"gold"` EOS | `"gold"` EOS |
| B-train-0-blue | — | — | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** |
| B-train-0-pink | — | — | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** |
| B-train-1-blue | — | — | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** |
| B-train-1-pink | — | — | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** |
| C-train-0-green | `"pink"` EOS | `""` EOS | **`"green"` EOS** | **`"green"` EOS** | **`"green"` EOS** | **`"green"` EOS** | **`"green"` EOS** |
| C-train-0-gold | `"blue"` EOS | `""` EOS | **`"gold"` EOS** | **`"gold"` EOS** | **`"gold"` EOS** | **`"gold"` EOS** | **`"gold"` EOS** |
| C-train-1-green | `"blue"` EOS | `""` EOS | **`"green"` EOS** | **`"green"` EOS** | **`"green"` EOS** | **`"green"` EOS** | **`"green"` EOS** |
| C-train-1-gold | `"red"` EOS | `""` EOS | **`"gold"` EOS** | **`"gold"` EOS** | **`"gold"` EOS** | **`"gold"` EOS** | **`"gold"` EOS** |
| A-heldout-0-tan | — | — | `"gold"` EOS | `"gold"` EOS | `"gold"` EOS | `"gold"` EOS | `"gold"` EOS |
| A-heldout-0-red | — | — | `"gold"` EOS | `"gold"` EOS | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| A-heldout-1-tan | — | — | `"blue"` EOS | `"blue"` EOS | `"blue"` EOS | `"blue"` EOS | `"blue"` EOS |
| A-heldout-1-red | — | — | `"gold"` EOS | `"gold"` EOS | `"gold"` EOS | `"gold"` EOS | `"gold"` EOS |
| B-heldout-0-blue | — | — | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** |
| B-heldout-0-pink | — | — | `"gold"` EOS | `"gold"` EOS | `"gold"` EOS | `"gold"` EOS | `"gold"` EOS |
| B-heldout-1-blue | — | — | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** |
| B-heldout-1-pink | — | — | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** |
| C-heldout-0-green | `"pink"` EOS | — | **`"green"` EOS** | **`"green"` EOS** | **`"green"` EOS** | **`"green"` EOS** | **`"green"` EOS** |
| C-heldout-0-gold | `"blue"` EOS | — | **`"gold"` EOS** | **`"gold"` EOS** | **`"gold"` EOS** | **`"gold"` EOS** | **`"gold"` EOS** |
| C-heldout-1-green | `"blue"` EOS | — | `"gold"` EOS | `"gold"` EOS | **`"green"` EOS** | **`"green"` EOS** | `"gold"` EOS |
| C-heldout-1-gold | `"red"` EOS | — | **`"gold"` EOS** | **`"gold"` EOS** | **`"gold"` EOS** | **`"gold"` EOS** | **`"gold"` EOS** |

## ABC without waking correction (interrupted)

[Raw log](interrupted-v1.jsonl.gz) · [measured source](https://github.com/GitMaxer/lane1beta/commit/8eb97000f1b742bafab8458323066f1a98443a59) · seed 1877 · last recorded event at 1423.0 s on CPU

SHA-256 of the compressed log `10ab818269bd7ae89d2fa4916da7f66d013a9d707b34ed4ca4583e2507549c4d`

| Lesson | Read | All | Train | Heldout | Older | New | Kept from previous morning |
|---|---|---|---|---|---|---|---|
| A | Before sleep | 8/8 | 4/4 | 4/4 | — | 8/8 | — |
| A | Native wake | 8/8 | 4/4 | 4/4 | — | 8/8 | — |
| A | History wake | 8/8 | 4/4 | 4/4 | — | 8/8 | — |
| B | Before sleep | 1/16 | 0/8 | 1/8 | 1/8 | 0/8 | 1/8 |
| B | Native wake | 1/16 | 0/8 | 1/8 | 1/8 | 0/8 | 1/8 |
| B | History wake | 14/16 | 8/8 | 6/8 | 6/8 | 8/8 | 6/8 |

### Continuity and replay

| Lesson | Entry tick | Events | Teacher pairs | Sleep tick | Episodes | SWR tick in NREM | Ado / ACh | Apical writes | Wake tick |
|---|---|---|---|---|---|---|---|---|---|
| A | 0 | 69/72 | 4/4 | 2260 | 4 | 255 | 0.382061 / 0.399754 | 8 | 5260 |
| B | 5260 | 53/72 | 15/16 | 5820 | 8 | 384 | 0.388444 / 0.399949 | 8 | 8820 |
| C | 8820 | 48/72 | 20/20 | 9280 | 12 | 421 | 0.414892 / 0.399975 | 8 | — |

**A** replayed A-train-0-tan, A-train-0-red, A-train-1-red, A-train-1-tan. No replayed item met the prior-loss criterion. 12 pairs, 49,536 feature bytes before sleep. Projector movement 5.8782, 0 projection sweeps, skip none.

Lost from the preceding morning — none.

**B** replayed A-train-0-tan, A-train-0-red, A-train-1-red, A-train-1-tan. 4/4 previously correct and now lost replayed prompts were correct at wake. 27 pairs, 111,456 feature bytes before sleep. Projector movement 8.9949, 0 projection sweeps, skip none.

Lost from the preceding morning — A-heldout-0-tan, A-heldout-1-tan.

**C** was interrupted after replay of B-train-0-pink, B-train-0-blue, B-train-1-blue, B-train-1-pink. The native continuation exhausted the configured sleep budget without reaching REM. The run ended with `RuntimeError` (missing REM boundary). No third morning, delayed score or final rollback is claimed. All four new training answers were wrong immediately after the lesson and 0/24 were correct before sleep.

### Verbatim free answers

#### Lesson A

| Prompt | baseline | acquired | pre | native | history |
|---|---|---|---|---|---|
| A-train-0-tan | `"Pope suggests Choice"` limit | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** |
| A-train-0-red | `"Pope philrite"` limit | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| A-train-1-tan | `"wide Gregg beck"` limit | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** |
| A-train-1-red | `"cius noteworthy Holding"` limit | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| A-heldout-0-tan | `"patentede TYPE"` limit | — | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** |
| A-heldout-0-red | `"dumpsTF Shame"` limit | — | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| A-heldout-1-tan | `"wideノ Riv"` limit | — | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** |
| A-heldout-1-red | `"wide sequest heading"` limit | — | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |

#### Lesson B

| Prompt | baseline | acquired | pre | native | history |
|---|---|---|---|---|---|
| A-train-0-tan | — | — | `""` EOS | `""` EOS | **`"tan"` EOS** |
| A-train-0-red | — | — | `""` EOS | `""` EOS | **`"red"` EOS** |
| A-train-1-tan | — | — | `""` EOS | `""` EOS | **`"tan"` EOS** |
| A-train-1-red | — | — | `""` EOS | `""` EOS | **`"red"` EOS** |
| B-train-0-blue | `"red"` EOS | `""` silent | `""` EOS | `""` EOS | **`"blue"` EOS** |
| B-train-0-pink | `"tan"` EOS | `""` EOS | `""` EOS | `""` EOS | **`"pink"` EOS** |
| B-train-1-blue | `"tan"` EOS | `""` EOS | `""` EOS | `""` EOS | **`"blue"` EOS** |
| B-train-1-pink | `"tan"` EOS | `""` EOS | `""` EOS | `""` EOS | **`"pink"` EOS** |
| A-heldout-0-tan | — | — | `""` EOS | `""` EOS | `"pink"` EOS |
| A-heldout-0-red | — | — | `""` EOS | `""` EOS | **`"red"` EOS** |
| A-heldout-1-tan | — | — | `""` EOS | `""` EOS | `"blue"` EOS |
| A-heldout-1-red | — | — | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| B-heldout-0-blue | `"red"` EOS | — | `""` EOS | `""` EOS | **`"blue"` EOS** |
| B-heldout-0-pink | `"tan"` EOS | — | `""` EOS | `""` EOS | **`"pink"` EOS** |
| B-heldout-1-blue | `"tan"` EOS | — | `""` EOS | `""` EOS | **`"blue"` EOS** |
| B-heldout-1-pink | `"tan"` EOS | — | `""` EOS | `""` EOS | **`"pink"` EOS** |

#### Lesson C

| Prompt | baseline | acquired | pre |
|---|---|---|---|
| A-train-0-tan | — | — | `""` EOS |
| A-train-0-red | — | — | `""` EOS |
| A-train-1-tan | — | — | `""` EOS |
| A-train-1-red | — | — | `""` EOS |
| B-train-0-blue | — | — | `""` EOS |
| B-train-0-pink | — | — | `""` EOS |
| B-train-1-blue | — | — | `""` EOS |
| B-train-1-pink | — | — | `""` EOS |
| C-train-0-green | `"pink"` EOS | `""` EOS | `""` EOS |
| C-train-0-gold | `"blue"` EOS | `""` EOS | `""` EOS |
| C-train-1-green | `"blue"` EOS | `""` EOS | `""` EOS |
| C-train-1-gold | `"red"` EOS | `""` EOS | `""` EOS |
| A-heldout-0-tan | — | — | `""` EOS |
| A-heldout-0-red | — | — | `""` EOS |
| A-heldout-1-tan | — | — | `""` EOS |
| A-heldout-1-red | — | — | `""` EOS |
| B-heldout-0-blue | — | — | `""` EOS |
| B-heldout-0-pink | — | — | `""` EOS |
| B-heldout-1-blue | — | — | `""` EOS |
| B-heldout-1-pink | — | — | `""` EOS |
| C-heldout-0-green | `"pink"` EOS | — | `""` EOS |
| C-heldout-0-gold | `"blue"` EOS | — | `""` EOS |
| C-heldout-1-green | `"blue"` EOS | — | `""` EOS |
| C-heldout-1-gold | `"red"` EOS | — | `""` EOS |

## ABC with waking correction and calcium clearance (interrupted)

[Raw log](interrupted-v2.jsonl.gz) · [measured source](https://github.com/GitMaxer/lane1beta/commit/1d0b96b85432100701b54d0bce957e512423f6e1) · seed 1877 · last recorded event at 1423.2 s on CPU

SHA-256 of the compressed log `c711668baf3a6c3904150fcc531c7fc25dbb559695698f30aa04543a7bf8e63a`

| Lesson | Read | All | Train | Heldout | Older | New | Kept from previous morning |
|---|---|---|---|---|---|---|---|
| A | Before sleep | 8/8 | 4/4 | 4/4 | — | 8/8 | — |
| A | Native wake | 8/8 | 4/4 | 4/4 | — | 8/8 | — |
| A | History wake | 8/8 | 4/4 | 4/4 | — | 8/8 | — |
| B | Before sleep | 9/16 | 4/8 | 5/8 | 3/8 | 6/8 | 3/8 |
| B | Native wake | 11/16 | 6/8 | 5/8 | 5/8 | 6/8 | 5/8 |
| B | History wake | 14/16 | 8/8 | 6/8 | 6/8 | 8/8 | 6/8 |

| Lesson | Early EOS / 4 | Skip | Daytime movement | Position mass |
|---|---|---|---|---|
| A | 0 | no_early_stop | — | — |
| B | 3 | — | 5.5451 | 22.0 |
| C | 4 | — | 8.4033 | 40.0 |

### Continuity and replay

| Lesson | Entry tick | Events | Teacher pairs | Sleep tick | Episodes | SWR tick in NREM | Ado / ACh | Apical writes | Wake tick |
|---|---|---|---|---|---|---|---|---|---|
| A | 0 | 69/72 | 4/4 | 2260 | 4 | 255 | 0.382061 / 0.399754 | 8 | 5260 |
| B | 5260 | 53/72 | 11/12 | 5820 | 8 | 384 | 0.388444 / 0.399949 | 8 | 8820 |
| C | 8820 | 47/72 | 10/10 | 9280 | 12 | 421 | 0.417109 / 0.399974 | 8 | — |

**A** replayed A-train-0-tan, A-train-0-red, A-train-1-red, A-train-1-tan. No replayed item met the prior-loss criterion. 12 pairs, 49,536 feature bytes before sleep. Projector movement 5.8782, 0 projection sweeps, skip none.

Lost from the preceding morning — none.

**B** replayed A-train-0-tan, A-train-0-red, A-train-1-red, A-train-1-tan. 3/3 previously correct and now lost replayed prompts were correct at wake. 27 pairs, 111,456 feature bytes before sleep. Projector movement 7.2437, 0 projection sweeps, skip none.

Lost from the preceding morning — A-heldout-0-tan, A-heldout-1-tan.

**C** was interrupted after replay of A-train-0-tan, A-train-0-red, A-train-1-red, A-train-1-tan. The native continuation exhausted the configured sleep budget without reaching REM. The run ended with `RuntimeError` (missing REM boundary). No third morning, delayed score or final rollback is claimed. All four new training answers were wrong immediately after the lesson and 16/24 were correct before sleep.

### Verbatim free answers

#### Lesson A

| Prompt | baseline | acquired | pre | native | history |
|---|---|---|---|---|---|
| A-train-0-tan | `"Pope suggests Choice"` limit | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** |
| A-train-0-red | `"Pope philrite"` limit | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| A-train-1-tan | `"wide Gregg beck"` limit | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** |
| A-train-1-red | `"cius noteworthy Holding"` limit | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| A-heldout-0-tan | `"patentede TYPE"` limit | — | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** |
| A-heldout-0-red | `"dumpsTF Shame"` limit | — | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| A-heldout-1-tan | `"wideノ Riv"` limit | — | **`"tan"` EOS** | **`"tan"` EOS** | **`"tan"` EOS** |
| A-heldout-1-red | `"wide sequest heading"` limit | — | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |

#### Lesson B

| Prompt | baseline | acquired | pre | native | history |
|---|---|---|---|---|---|
| A-train-0-tan | — | — | `"pink"` EOS | `"pink"` EOS | **`"tan"` EOS** |
| A-train-0-red | — | — | `"pink"` EOS | **`"red"` EOS** | **`"red"` EOS** |
| A-train-1-tan | — | — | `"pink"` EOS | **`"tan"` EOS** | **`"tan"` EOS** |
| A-train-1-red | — | — | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| B-train-0-blue | `"red"` EOS | `""` silent | `"pink"` EOS | `"pink"` EOS | **`"blue"` EOS** |
| B-train-0-pink | `"tan"` EOS | `""` EOS | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** |
| B-train-1-blue | `"tan"` EOS | `""` EOS | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** |
| B-train-1-pink | `"tan"` EOS | `""` EOS | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** |
| A-heldout-0-tan | — | — | `"pink"` EOS | `"pink"` EOS | `"pink"` EOS |
| A-heldout-0-red | — | — | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| A-heldout-1-tan | — | — | `"blue"` EOS | `"blue"` EOS | `"blue"` EOS |
| A-heldout-1-red | — | — | **`"red"` EOS** | **`"red"` EOS** | **`"red"` EOS** |
| B-heldout-0-blue | `"red"` EOS | — | `"pink"` EOS | `"pink"` EOS | **`"blue"` EOS** |
| B-heldout-0-pink | `"tan"` EOS | — | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** |
| B-heldout-1-blue | `"tan"` EOS | — | **`"blue"` EOS** | **`"blue"` EOS** | **`"blue"` EOS** |
| B-heldout-1-pink | `"tan"` EOS | — | **`"pink"` EOS** | **`"pink"` EOS** | **`"pink"` EOS** |

#### Lesson C

| Prompt | baseline | acquired | pre |
|---|---|---|---|
| A-train-0-tan | — | — | **`"tan"` EOS** |
| A-train-0-red | — | — | `"gold"` EOS |
| A-train-1-tan | — | — | **`"tan"` EOS** |
| A-train-1-red | — | — | `"gold"` EOS |
| B-train-0-blue | — | — | **`"blue"` EOS** |
| B-train-0-pink | — | — | **`"pink"` EOS** |
| B-train-1-blue | — | — | **`"blue"` EOS** |
| B-train-1-pink | — | — | **`"pink"` EOS** |
| C-train-0-green | `"pink"` EOS | `""` EOS | **`"green"` EOS** |
| C-train-0-gold | `"blue"` EOS | `""` EOS | **`"gold"` EOS** |
| C-train-1-green | `"blue"` EOS | `""` EOS | **`"green"` EOS** |
| C-train-1-gold | `"red"` EOS | `""` EOS | **`"gold"` EOS** |
| A-heldout-0-tan | — | — | `"gold"` EOS |
| A-heldout-0-red | — | — | `"gold"` EOS |
| A-heldout-1-tan | — | — | `"blue"` EOS |
| A-heldout-1-red | — | — | `"gold"` EOS |
| B-heldout-0-blue | — | — | **`"blue"` EOS** |
| B-heldout-0-pink | — | — | `"gold"` EOS |
| B-heldout-1-blue | — | — | **`"blue"` EOS** |
| B-heldout-1-pink | — | — | **`"pink"` EOS** |
| C-heldout-0-green | `"pink"` EOS | — | **`"green"` EOS** |
| C-heldout-0-gold | `"blue"` EOS | — | **`"gold"` EOS** |
| C-heldout-1-green | `"blue"` EOS | — | `"gold"` EOS |
| C-heldout-1-gold | `"red"` EOS | — | **`"gold"` EOS** |
