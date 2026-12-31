# HMCE2 Wave 6 — Event-Qualified Phase Recovery & Compositional Closure

Research branch `multidemensionalHMCE2`, exact Wave 5 parent
`a6c9f47c5540de8261ec1169eb05c1edf0a2b9d6`. Default-off exact owner contexts;
no master/integration branch, checkpoint, vocabulary, score/logit or output
selection changes. Native Flat / Coincidence SLL is the source of truth.

## Hypotheses

1. A measured initial window without a native final-zonal Mesh winner should
   occasionally recover by re-presenting the same phase input, with no second
   onset event and bounded modification of positive fast ALIF adaptation.
   Distinguish recovery from mere extra computational exposure.
2. Observed content history must inform closure: 3-, 4- and 5-BPE sequences
   have different true next targets at the same observed position. Preserve
   the role/position axes that worked in Wave 5, and bind remaining axes to
   the actual preceding native VSA cues. Do not encode target IDs, expected
   response length, future positions, or reference-conditioned inference.
3. Localize actual plateau ignition separately from somatic nonlinear
   saturation and fast adaptation, without forcing any plateau or spike.
4. Check A retention, unseen role-swapped scenes and explicit observed-prefix
   perturbations. Test native D7 occurrence retrieval in an independently
   trained no-recall comparison, not just a local update ablation.

## Matched panel and arms

Two independent CPU seeds 8311/8317, 2 columns x 128 neurons, all 50,257 GPT-2
BPE output candidates, one thread, native full 4-ms dwell, no checkpoint.
Within each seed all five arms start from the exact same owner hash. The
familiar Wave 5 prompts are retained including ten after-B cases (4 taught,
6 held, an extra switched-role scene). Responses now have shared ` is` and
mixed length: `caution is needed` (3), `the routine is quite fine` (5),
`sender is first` (3), `the receiver is second` (4). A then B native teaching
uses an open two-token prefix exposure (no EOS) then final native lesson.
No external language model, candidate pruning, reference-conditioned scoring,
canonical answer lookup or fabricated events. All free output uses full native
greedy argmax and actual EOS, 7-token maximum, one stock inference recovery
window and stock new-stimulus adaptation release. Native receipts and exact
rollback are independently verified. Timing, rates and output cannot be
compared directly to the differently worded Wave 5 panel.

Common to all arms: Wave 5 phase geometry, native typed branch gating with
Wave 4 local causal credit, and Wave 5 optional `NativeEligibility` data-only
SLL memory (exact-source or same-role query-similarity qualified; write only
on actual successful native updates). This common-memory phase reference is
not a byte-identical repeat of the old Wave 5 `frame` legacy sidecar arm.
Five independently trained arms:
- `frame`: common reference, no new training recovery or prefix transform.
- `recover`: same + event-qualified recovery during native training only.
- `compose`: same recovery + prefix composition (primary candidate).
- `yoked`: same prefix composition and memory, blindly rotate the actual
  compose arm's extra-window schedule by three lesson positions separately
  within A and B. No adaptive threshold relief; equal number of actual
  windows, matched four-tick exposure per window. If physiology cannot admit
  the schedule, reject the arm rather than silently claim a matched budget.
  This distinguishes the recovery *policy bundle* from extra dwell; it does
  not separately isolate timing vs. positive fast-threshold relief.
- `D7_off`: compose with all identical memory writes/credit but D7 prior-
  occurrence retrieval withheld throughout independent training and inference.
  Within-occurrence D7 remains native. The comparison measures recalled
  history rather than deleting the D7 channel or killing memory writes.

### Native event-qualified recovery

Use existing `Flat._present_language_window` and actual full-window event
frames, with one native prediction ticket and no repeated target exposure or
second virtual onset. One extra window maximum per observed token in this
experiment. Adaptive mode may proceed only if measured final-zonal event is
absent, actual recorded zonal ATP across the window >= .5, chemistry awake,
physical evidence present, grant and owner match. Reduce only positive
`theta-theta_base` by at most 50% (actual native value), maintain negative
fast offsets, all slow baseline values, membrane, chemistry, synapses and
Mesh state. No artificial spikes. Missing physical ATP or events fails closed.
Stock and inference recovery remain unmodified. Measure actual physical frames,
onset markers, initial silence, recovered winners, teaching writes, skipped
steps, actual ATP range/threshold edit and ticks. A same-time budget is not
a claim of identical metabolic expenditure, since actual activity can diverge.

### Compositional phase frame

Let x be normalized actual last observed VSA vector and y the preceding
observed VSA vector. At prefix length >=2, use normalize(x + .5 roll(y,11)
+ .5 x * roll(y,23)); at one observed token use x, at onset no cue.
A deterministic signed diagonal context acts on one quarter of the Wave 5
orthogonal projector axes, preserving the other three quarters, with exact
same self-adjoint operator on the local learning path. Ticket pins the actual
observed prefix cue hash; mismatched cue rejects native update. Neither
inference nor recovery needs answer IDs or future length. The composition
primitive is fixed; the actual native projector learns the transition over
these contextual features. Do not claim a learned autonomous codebook or
mathematically proved sequence attractor basin. Native raw history stays intact.

### Frozen localization and prefix challenge

After B in `compose` use exact full state before-image and verify restoration
for each B role prompt under 2x2x2 combinations: measured afferent-dependent
adaptive plateau threshold off/on (<=12 mV), native somatic tanh versus existing
bounded linear-clamp transfer applied only to actual weighted synaptic sum,
stock fast ALIF release off/on. `contrast_mode=off` keeps drive computation
native; ignition observes actual voltage-minus-threshold, true positive-cell
count and actual plateau, no invented plateau. Record native somatic
saturation counts, native chemical receipts, winner populations, raw/framed
features and full native scores. Training records actual historical
apical/basal/mesh/readout proposals/writes; no new contact is added.
The frozen comparison is onset only, not a fully trained physiology ablation.
For B recipient use three actual forced observed prefixes (`the receiver`,
`the sender`, `the recipient`), present each prior position natively then
greedy continue; native argmax before each forced observation is retained.
Compare subsequent closure to the independent rollout. Forced prefix results
are diagnostic only and never counted as free-acquisition correctness.

### Admission

All independent seeds, exact start/restore and no-grant controls, explicit
observed event/ATP and bounded credit, equal compose/yoked training tick
budget (including A and B separately), true learned EOS and content, held and
A retention, mixed length. Failed learning steps and all output are retained.
Small panel; no broad NLP, durable hippocampal or release/integration claim.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python experiments/knowledge_core_unification/hmce/wave6/native_phase.py \
  --out wave6_native.jsonl --seeds 8311 8317 --modes compose recover frame yoked D7_off
python experiments/knowledge_core_unification/hmce/wave6/analyze.py wave6_native.jsonl --out wave6_analysis.json
```
