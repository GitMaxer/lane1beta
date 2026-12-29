# Frontier 03.3.5 · Which parts of a relation reach speech?

[Design](README.md) · [Methods and reproducibility](METHODS.md) · [Full tables and output ledgers](MEASUREMENTS.md)
· [Terminal teaching](TERMINAL_RESULTS.md)

**Decision — retain the input and transfer prototypes for research. Keep production unchanged.**
With a supplied three-role structure, the assisted speaker produced the
correct word and a learned end token on 144/144 questions. The calibration
pair for that word was withheld on each question. All nine words had been
taught. The unaided speaker on the same instances answered 8/144. In a
separate test with a supplied context memory, changing the context changed
the selected fact. When asked for two words the speaker still stopped
after at most one.

Fourteen isolated Flat 4×256 CPU instances across seven seeds contributed
4,158 recorded free responses, including controls and retention checks.
All 77 extra verification repeats matched and are outside the counts.
These are repeated measurements on small controlled panels. The units of
replication are the trained instances. No GPU or master checkpoint was used.

![Free speech by seed, target, input condition and instruction](binding.svg)

## 1. Separating identities at the input

In each ordinary training run, both prompts for red and bag selected CA3
index 4. In all four contrast runs, red selected 4 and bag selected 7.
Distinct consistent single poles across the words rose from eight to nine.
The entire CA3 bank grew from 16 to 18 entries and the rank of the nine
prepared speech vectors rose from eight to nine. Indices are local to
each instance. In [03.3.4](../frontier0334/RESULTS.md) all 16 requests
for red failed under alignment. In the new ordinary runs the full map
failed on bag instead. A shared address is a more reproducible observation
here than the identity of the losing word.

| Isolated lexical evaluation | Native training | Contrast training |
|---|---:|---:|
| Seen wording | 31/36 | 36/36 |
| Withheld wording | 31/36 | 36/36 |
| Both prompts with the input hook removed | 62/72 | 72/72 |
| Red and bag under training conditions | 8/16 | 16/16 |

The input [contrast rule](../../../tools/probes/frontier_lexical.py)
increases the component along a unique distinctive token while preserving
norm and perpendicular orientation. It adjusted **744 of 744** measured
training reads across all nine words. The effect extends beyond short
words. Bag accounts for eight additional lexical successes. On native
1906, white was emitted correctly twice but lacked an event for the stop.
Both answers became exact under contrast. No other lexical answer was lost.
The lexical separation criterion passed. This experiment cannot isolate
short-word filtering as the sole cause.

## 2. Carrying directions outside the calibrated span

The [scene readout](../../../tools/probes/frontier_role_space.py) extracts
the requested role from three facts given in each question. The schema and
role vocabulary are supplied. Each instance has two assignments, six
ordered role pairs and three rows. Exact requires a full-vocabulary greedy
decision followed by learned EOS. Only the first speech query changes
between direct and transport. All 288 transport cases and all 288 omit
cases excluded the intended calibration pair. Each question still contains
the answer among other possible values.

| First speech query | Native /144 | Contrast /144 | Native reciprocal /72 | Contrast reciprocal /72 |
|---|---:|---:|---:|---:|
| Stock | 13 | 8 | 0 | 0 |
| Direct role vector | 100 | 134 | 36 | 62 |
| Ridge on all nine words | 128 | 144 | 56 | 72 |
| Cyclically mispaired activations | 0 | 0 | 0 | 0 |
| Ridge on eight retained words | 16 | 2 | 0 | 0 |
| Transport on the same eight | **124** | **144** | **52** | **72** |
| Unlabeled bank with direct fallback | 116 | 134 | 47 | 62 |

Eight centered points span at most seven dimensions. A centered ridge
fit discards components of the displacement in at least 57 of the 64
dimensions. Transport keeps a shared multiple of that displacement and
fits the residual inside the observed span. Across 36 fits per cohort the
median gain was 0.302 on native and 0.841 on contrast. The corresponding
median held-word cosines rose from 0.923 to 0.988 and from 0.580 to 0.999
against the prepared lexical speech directions. This assumes some shared
orientation between sensory and speech coordinates. The [counterexample](METHODS.md)
shows when that assumption fails.

- **Native passed the primary transfer criterion.** Three instances
  improved over direct and one tied. There were 30 gains and six losses,
  including 26 recovered immediate stops out of 28. Of the 20 transport
  errors, bag became red 12 times and ball four times. Ball became red
  four times.
- **Contrast missed the separate incremental criterion.** There were ten
  gains, all recovered immediate stops, and no losses. Only two instances
  strictly improved over direct. The other two already answered 36/36.
  The protocol required three improvements. All 144 transport outputs
  matched full calibration. The unassisted stock score declined by five
  versus the ordinary training cohort.
- **The bank result requires caution.** On contrast it accepted zero
  poles. Best cosine was near .85, but the largest lead was below .00038
  against a required .08. All 134 successes came through direct fallback.
  On native the bank accepted 100/144 reads.
- In each cohort transport answered 12/12 two-cue conjunctions and
  preserved stock behavior on 12/12 ambiguous inputs. The three
  instructions produced identical IDs in all 12 sets in each cohort.
  Neither cohort completed a set of ordinary, silent and double responses.

## 3. What changing just the context does

The [second study](EPISODE.md) trained three fresh instances on single
words and same-class imitation pairs. A separate four-factor array holds
six supplied facts. It retains a context, person, color and object per
fact. A pending observation and a conflicting key remain unavailable.
The question contains only context, cue and requested role. The array
and instruction prototypes are external. The facts were never consolidated
into native synapses.

| Probe | Exact | Additional check |
|---|---:|---|
| Stock, no access to the facts | 1/108 | 0/54 reciprocal pairs |
| Memory with fixed content plan | 104/108 | 50/54 reciprocal pairs |
| Memory with instruction weights | 104/108 | 50/54 reciprocal pairs |
| Exchange context at lookup | 0/108 original | 104/108 for the other context |
| Rotate instruction weights | 0/54 | 52/54 on matched unrotated questions |
| Requested silence | 54/54 | 52/54 also correct on ordinary request |
| Requested two words | 0/54 | 52 correct starts, two immediate stops |

On [instance 1909](decisions-1909.csv) the North question “Which color
goes with John now?” emitted black (2042, 50256). South emitted white
(2330, 50256). Exchanging just the context at lookup reversed both.
The silent North request emitted 50256 alone. The request to give the
color and then repeat John emitted 2042, 50256. It needed 2042, 1757, 50256.

Context dependence passed. With a fixed plan, zero of 54 cues had both
correct speech and silence. The soft instruction mixture improved that
joint endpoint to 52/54 with no ordinary losses. All 12 fallback questions
preserved stock behavior. The stronger instruction criterion failed on
every seed. Even with assistance, only 2/27 taught two-word imitation
examples ended exactly. The difficulty already exists on familiar pairs.

## 4. Why changing terminal teaching was insufficient

The [exploratory reruns](TERMINAL.md) changed only the third teaching
position to a neutral direction, 90 calls per instance. The 18 ordinary
questions per seed here are the cyclic subset. Shared free query hashes
matched across retraining. The intervention preserved every prior ordinary
and silence success. Both reached 54/54. All 54 two-word requests now
started correctly and all 54 selected EOS next. Zero reached the correct
two-word prefix. The benefit criterion failed. Even on the taught
imitation pairs, assistance yielded 0/27 exact doubles. On 1909 the
speaker emitted “John Mark Mark” on a taught pair and exhausted its budget.

Two [matched analyses](TERMINAL_RESULTS.md) separate delivery from outcome.

1. For the 52 double requests with a correct start and second event in both
   runs, the median paired change in the EOS margin was +0.08980. It rose
   in 29 and fell in 23. Per-seed median changes were −1.34978, +1.02865
   and +0.10508. The effect had no consistent direction.
2. Within each run, compare the ordinary and double instructions after
   the same correct first ID. In all 52 original and 54 retrained pairs,
   the second query hash, physical feature hash and EOS margin differed.
   The winning token remained EOS every time. Hash inequality gives no
   measure of signal size. Other prompt and history differences can also
   change these features.

Training registered 311 calls without a Mesh winner out of 1,350 in the
original episode study and 326/1,350 after retraining. In the reruns the
counts were 34/540 first, 191/540 second and 101/270 third. The second
position includes both single-answer stops and two-word continuations.
These counts cannot assign failures to a specific target. Each observed
premature EOS above was an actual decision with a physical event.

## Integrity and next experiment

An [initial episode matrix](METHODS.md) stopped on a trained-state
fingerprint mismatch. All three incomplete jobs and their [54 outputs](excluded.csv)
are excluded. The corrected memory capture verified restoration before
testing. Among the 4,158 retained responses there were 41 missing-event
finishes (five white lexical checks on native 1906 and 36 on 1908),
14 budget finishes in the follow-up and 4,103 learned stops. A learned
stop can still be wrong. No missing event counted as silence.

The next discriminating test is to separate second-position teaching
by target type, then compare stop and continue with the same first word
and matched prefix history. Record physical coverage, the second target's
rank and its margin against EOS before trying position-specific updates.
Require correct two-word responses including the final EOS, no regression
on ordinary answers or silence, and replication on a larger independent
lexicon before considering integration.
