# Frontier 03.3.6 · Position-resolved synaptic plasticity and continuation geometry

[Findings](RESULTS.md) · [Measured tables](MEASUREMENTS.md) · [Response map](continuation.svg)
· [Independent vocabulary](TRANSFER.md) · [Reproduction and exclusions](METHODS.md)

## Protocol before collection

Following [03.3.5](https://github.com/GitMaxer/lane1beta/blob/0faf7f3edcf2f0eb2772fe51d33570c854416359/reports/research/frontier0335/RESULTS.md), locate a failure at the
second speech decision. In 52 original and 54 retrained matched requests
the speaker produced different second physical features but always
selected EOS. The previous missing-event total mixed two kinds of
teaching. Separate stop and continuation targets and test whether a local
change in projector learning or the current input can restore the next
word while retaining the ability to stop.

Use 15 new Flat 4×256 instances in separate CPU processes. Pair conditions
by seed 1910–1912, retaining all instances. Use the same 10 waves and
180 Echo presentations as in [terminal teaching](https://github.com/GitMaxer/lane1beta/blob/0faf7f3edcf2f0eb2772fe51d33570c854416359/reports/research/frontier0335/TERMINAL.md).
All nine words are familiar. Each wave includes nine single words and
nine same-class pairs. The 18 cross-class test pairs per seed do not
occur in teaching. Keep the assigned BPE vocabulary of 50,257 tokens,
physical tick checks and free native generation with one recovery window
and three decisions. Nothing masks a token, selects a forced prefix,
changes scores after the read, or sets a stopping threshold.

## Matched designs

All conditions teach a neutral third direction. At test time the assisted
two-phase plan releases to neutral on the third decision. This supplied
timing prior changes the previous protocol. Hold retains the previous
second direction to measure its influence. Each neutral phase is a real
input and can emit a word. The first decision and native generation loop
are unchanged. Facts and instruction prototypes use the [same external
four-factor memory](https://github.com/GitMaxer/lane1beta/blob/0faf7f3edcf2f0eb2772fe51d33570c854416359/reports/research/frontier0335/EPISODE.md). Context facts are outside
Flat. Echo prompts supply their own input directions. No facts, test
questions, requested silences or expected test answers enter training.

| Condition | Second-position projector writes | Second-position analog input | Extra second teaching window |
|---|---|---|---|
| reference | native | native mixture | no |
| credit | balanced | native mixture | no |
| focus | native | current direction | no |
| combined | balanced | current direction | no |
| recovery | balanced | current direction | up to one |

The isolated [intervention](../../../tools/probes/frontier_continuation.py)
uses zero-based indices 0, 1, 2. On the second teaching position there
are nine requests for EOS and one for each of nine words per wave. Weight
these ten targets inversely to the square root of frequency, normalized
to mean one across scheduled presentations. The factors are 0.5 for
a stop and 1.5 for a word. Apply only to the scalar of the existing
rank-one projector write, after prediction validation and other credit
calculations. Total scheduled weight is unchanged. Effective update mass
can differ due to physiology, activity, error and missing events. No
credit is created when the native learner skips a presentation.

Focus rotates the unit normalized sum of contextual cues m toward the
current unit query q before the temporal codec. Use unit(m + 4q) times
the original norm. This preserves a contribution from context, including
the previous token. Even a perpendicular residual can displace the new
direction. The maximum angle to q is asin(1/4) for unit m. Measure the
cosine before, after and following the codec. Focus applies at position
one in teaching and assisted evaluation, including requests to stop.
Stock and refused requests bypass all input interventions. The recovery
condition alone gives the second teaching decision one extra physical
window if activity is absent. Credit changes can affect subsequent neural
states. Compare retrained systems without assuming identical weights.

## Controls and endpoints

Each instance records 224 free responses. Repeat the first example of
each named arm once for verification only. Use nine isolated single and
nine paired Echo probes raw, assisted and assisted again after all cases.
Stock and bound each receive 18 ordinary, silent and double requests
plus four unscored fallback cases. On the same double prompts run three
more interventions, each preserving the first query. Quiet substitutes
the neutral direction on the second decision. Roll rotates its 64
coordinates by one. Hold changes only decision three, repeating the
unreleased second query there. Score every arm against the original
request. Require identical pre-intervention evidence, stable weights
and clock restoration. Verify trained-state retention by exact assisted
recheck. Do not select instances by imitation quality.

Primary endpoint is exact assisted double speech, both IDs followed by
a learned EOS. Count a second rank only if the expected first ID was
emitted and the second decision had an event. Report first hits,
immediate stops, second stops, correct prefixes, other words, missing
events, unfinished prefixes and complete matched triples. Include every
trial in exact denominators. Score silence only on an actual immediate
EOS. Report paired losses of ordinary and silent successes separately.
Count training events, physical credit ticks, rank and actual projector
change by position and target type. Keep missing activity out of ranks.

- Test credit vs reference, focus vs reference, combined vs reference
  and recovery vs combined. For a useful gain require strictly more
  exact doubles on at least two seeds, no fewer on the third, at least
  one complete triple for each source role pooled, no loss of any
  previously exact ordinary or silent response and no fallback changes.
  Also require more exact doubles pooled than quiet and roll on that
  same training condition. Report the two conditional effects in the
  factorial design, and the difference of those effects.
- A prefix improvement without a learned final EOS does not pass.
  Distinguish correct initiation from continuation. Report previously
  familiar imitation performance, raw stock outcomes and all termination
  failures. These small, dependent observations are research evidence
  only. No installation, production weights or checkpoint writes.
