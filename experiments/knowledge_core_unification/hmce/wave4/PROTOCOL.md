# HMCE2 Wave 4 — Causal Spatiotemporal Credit Separation

Research branch only. Base Wave 3 head: `c02094b3eebf9cb1319b4f59ba46797292d34019`.
No master/checkpoint writes, no default activation, no token-logit interventions,
candidate vocabulary changes, reference-conditioned inference, or external LLM.

## Hypothesis and experiment

Wave 3 established physically distinct D1–D7 activity, but neither a
shared-token panel nor a disjoint-BPE panel established native content+EOS
acquisition. This wave asks whether separating *teaching* by observed spatial
contact, physical tick, contextual branch, and answer phase reduces competing
local credits, including the conflict between first content and closure.

Use an actual disposable Flat with 2 columns x 128 neurons, Coincidence SLL,
all 50,257 GPT-2 BPE outputs, one CPU thread, fixed 4 ms dwell, independent seeds
8311 and 8317. Use Wave 3's exact balanced four-class three-BPE panel; two
training prompts per family and two held prompts, shared scenes with role
swaps. Train A with a two-token open prefix exposure and then a final native
lesson; evaluate A. Train B identically; evaluate A and B including held cases.
No answer text or token ID enters the typing gate or retrieved continuity
trace. Only the native teaching call can identify a target as EOS; inference
retains its native learned EOS decision. Five token cap, native greedy score,
one recovery window allowed, verified raw physical provenance. Exact native
state rollback before/after each evaluation and between arms.

### Matched arms

- stock: untouched Wave 3 stock behavior;
- typed: Wave 3 contextual dendritic threshold proposals only;
- causal: typed thresholds + local causal credit + occurrence-external D7 trace;
- sham: same mechanism and masks, cyclically mismatched **teaching phase**.
  This is not Wave 3's spatial channel shuffle. Both new arms receive the
  same training inventory and physical tick budget. They do not consume
  necessarily equal total synaptic delta norms/chemistry after the intervention.

### Local causal receivers

The native SLL first verifies and consumes its own prediction receipt. Only
then can the explicit owner-scoped context modify its proposed update. The
raw forward weights, score vector, error and output vocabulary are not
changed by the hook. At the Mesh receiver, the allowed support is the actual
final zonal winner population on exact ordered physical frames, excluding
recurrent-only and unselected cells. Onset privileges early ticks; content
privileges the center; closure privileges late ticks. This is a conservative
local receiver rule, not the exact transpose of the forward representation.

Native basal dendritic `w_syn` writes are restricted to historically observed
afferents, physically assigned mask and actually participating branch. Native
apical `w_apical_gate` writes can only use the historical plateau in the
column's existing versioned receipt. D1/D2 favor onset; D3/D4 favor
relational content; D5 provenance and D6 salience have intermediate gates;
D7 favors continuity/closure. Signed semantic modulation is still the Wave 3
forward proposal; teaching contact weights use the absolute confidence of
known proposals, never treat source provenance as truth. No new contact is
sprouted by this experiment. Native chemistry, eligibility, clipping, and
FEP remain in control. Receiver proposal L2 cannot exceed stock's same-step
proposal and each local gain is at most 1.5. This is a **cap**, not a guarantee
of equal physical weight-update or metabolic budgets between divergent arms.

The readout uses an arm-local exponential moving average of prior actual
readout features in each native teaching phase. Before a new local readout
write, subtract half of the feature component overlapping each *other*
phase's previous prototype, capped at original norm. This only changes the
learning vector at the native projector receiver (not scoring/decoding).
No phase prototype is used during generation. The rule has only three vectors,
and deliberately preserves the same native error, chemistry and full-vocab
objective. It is not a proof of learned semantic attractors.

### Retained D7 and localization

D7's bounded prior-afferent trace can now survive an occurrence within a
single research arm, after an actual native successful onset update and
observed query-stage afferents. Entry is keyed by exact source and model pins,
bound to the actual tree identities, up to 32 entries. It stores only the
query-phase measured amplitude, never answers, labels, output logits, target
IDs or future observations; stale source/model, unknown channel, absent
grant, newly initialized owner or held source cannot retrieve it. Recalled
amplitude is capped at 0.5. Exact source lookup is not semantic generalization;
this is an experimental sidecar, not native episodic consolidation or a
checkpoint schema. It is discarded at each arm boundary.

After B, separately inspect a frozen same-scene role-swapped query panel using
one fixed shared prefix ("the same") at positions 0, 1, 2. A full before-image
with strict digest verification is restored after each context. In candidate
arms also compare the trained B+ source with prior-occurrence D7 selectively
withheld, other channels and within-occurrence path intact. Record actual
branch raw/drive/plateau, formal L5 if available, legacy L5+L6, actual mean
Mesh population, native features, physical winner counts, chemistry per tick
and raw top-three full-vocab scores. Positions in a context are sequential
physical presentations, so position is confounded with cumulative history;
there is no claim of isolated positional causality. Distances are descriptive,
not a trained classifier or evidence of complete knowledge. Do not equate
angle values at different dimensionalities with transfer fidelity.

### Admission criteria

Check all four arms on both seeds; preserve failures, eventless/closure
decisions and exact outputs. Require physical support, no budget violations,
verified rollback, and a consistent increase over typed/stock and phase
sham of complete independently generated three-BPE content **plus native
EOS**, including held sources and retention of A after B. First-token
matches, intermediate feature contrasts, changed local credit or D7
reinstatement alone do not admit the candidate for integration. The report
must describe any failed criteria and note that a small constructed panel is
not general NLP quality.
