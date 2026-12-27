# Wave50 — Context Discrimination & Endogenous Token Learning

Research branch only. No master checkpoint, production config change, release,
or claim of a fully trained organism. "Endogenous" here means the native
Mesh's own measured prediction errors guide the gain of its next local
teaching update; the native train-only target is still supervised.

## Motivation and hypotheses

Wave49 ([CI #259](https://github.com/GitMaxer/lane1beta/actions/runs/52161163867))
measured 28 native free generations after two synthetic training pairs. All
24 greedy cases selected EOS immediately; beam2 selected the wrong content
"basal" for all four queries. Initial raw EOS margin stayed positive after
AHP (about 60% actual conductance reduction) and GABA input (-25%) arms.
The engineered -80 threshold fixture saturated all observed cells above
threshold; the four auxiliary input context norms were zero. Therefore
neither physiological intervention nor hippocampal cue removal proved an
active cause. The earlier capacity sweep presented only four distinct
events in total, so it did not test reservation at capacity 8–32.

## Two-factor learning and paired threshold control

- `ziwago/organism/token_balance.py`: owner-bound, opt-in, nonpersistent
  training scope; hard physical tick limit including nonplastic query prep.
  Content/EOS each track an EMA of native pre-update scored NLL
  (0.75 previous + 0.25 current). Unscored positions do not update it.
  Until both classes have scored, factor is 1. Once both are observed,
  the class with lower error gets factor 0.5 + 0.5 * lower/higher;
  the higher- or equal-error class keeps 1. This preserves current
  physiological gain as an upper bound and never suppresses a class
  completely. Fixed parameters are preregistered, not fitted to protected
  prompts. This is a conservative relative credit intervention, not
  independent evidence that lower loss means knowledge.
- `flat.py`: before the existing SLL.learn, pass only this optional
  scaled native task modulation. The forward receipt, target, softmax
  error, event mask, local synaptic rule, chemistry, replay loss and
  decoder output remain unchanged. Observe the actual native loss only
  after learning; report factor and applied projector delta. No new
  checkpoint fields, teacher or EOS override at inference.
- `tools/probes/context_learning.py`: exact anchor, pinned disjoint
  train-only corpus and protected prompts. Four arms:
  spiking+hippocampus; plus existing dendritic imprint; SLL error
  balance only; both. Two ordered repetitions of the same two prompts
  by default. Fixed opportunities; disclose actual tick mismatch, since
  native extra dwell is event-dependent. No policy selection from panel.
  Before and after every arm, actual greedy free generation, no target
  or ngram lookup. Separate content and EOS denominators (scored,
  eventless, gated/nonupdated, unpresented), NLL, correct pre-update
  predictions, applied gain and weight delta. Record first native
  physical event, supra/refractory counts, cue norms and source statuses,
  raw EOS rank/margin, actual mesh input and score fingerprints,
  committed first-token discrimination and exact termination/recall.
  Different raw scores or outputs alone do not prove discrimination;
  distinct correct onsets and exact sequence recall are separate.
- Tiny fixture: compare untouched initialized thresholds with explicit
  -80 mV control, same deterministic firing setting, weights, codec,
  train events and recovery budget. Use a collision-free reversible
  word/punctuation fixture codec (including the scene/query newline);
  require native ID → decoded text → ID equality for every train
  stimulus and answer. Flat training reconstructs prompt text before
  clause/CA3 addressing, so the former lossy hash codec was a confound.
  Choose two contrasting questions over identical scene text from
  the pinned connected train family. The miniature synthetic codec
  and small organism do not establish trained checkpoint quality. The experiment
  uses actual integrated physical ticks and native credit with no
  surrogate. Pair presentation/phase/weight receipts and full state/RNG
  rollback are verified; budget failure must restore the exact source.
  On full organism use the repository's hard process limits.

## Genuine distinct-event allocation pressure

At each capacity C in 4,8,16,32, admit C different old addressed
synthetic-credit fixtures through actual native tick/record_credit, traverse
the same natural short NREM/REM/wake cycle with matched replay-clock veto,
then present C different new addressed events. Two extremes (old priority
100 vs new 1, reversed) with and without Wave48 allocation. Match physical
ticks, phases and FF weight hashes; validate hard queue bound, distinct
survivors, fresh/carried coverage, actual reservations. This proves queue
behavior only, not authentic learned memory or transfer from sleep.

## Validation

Six new pure tests and two native diagnostic tests in CI; full evidence JSON
artifacts, not generated metric constants. Actual CI outcomes pending.
