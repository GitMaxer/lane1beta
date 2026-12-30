# HMCE2 Wave 5 — Dendritic Contrast Restoration & Phase-Conditioned Sequence Attractors

Research branch `multidemensionalHMCE2` only. Exact published Wave 4 parent
`3da0536aa341e2b015a4d590b4eca7d54cf813d5`. Experimental explicitly granted
contexts; no master, checkpoint, vocabulary or default activation changes.

## Hypotheses and matched native acquisition

Wave 4 demonstrated native prefix protection but no exact content + EOS, and
strong attenuation between raw dendritic projection and branch drive. Test
whether a bounded physically supported contrast redistribution and causal
position/role coordinate can separate sequence transitions including EOS,
without teaching the output length to inference. Separately test persistent
native SLL eligibility state and local phase-specific readout credit.

CPU, one thread, two independent seeds 8311/8317, GPT-2 BPE vocabulary 50,257,
2 columns x 128 neurons, 4 ms dwell; exact same initialized owner for each arm.
Three arms: `wave4` (causal credit + Wave 3 branch binding and Wave 4 exact
source sidecar); `frame` (same Wave 4 plus phase-conditioned decoder axes);
`full` (frame + contrast redistribution, measured adaptive thresholds,
phase/position/role-conditioned local credit and owner-native D7 state).
Use actual Flat native teaching, A (two open-prefix then final lessons), then
B (same), native independent greedy generation, native learned EOS, at most
five content tokens, one native recovery window. Exact owner rollback and
stock/no-grant comparison. Fixed same teaching cases and exposures; wall time,
actual output and metabolic expenditure are not necessarily identical.

Answers (native BPE content, EOS excluded): `caution is needed` (3),
`routine is fine` (3), `sender is first` (3), `the receiver is second` (4).
The common BPE ` is` creates shared-token credit interference; at observed
position 3 native teaching may require EOS OR a content token. The coordinate
has no information about target IDs, reference sequence length or future
observations. After A score four cases; after B score ten cases (four trained,
six held, including a new role-swapped scene). Primary criterion exact content
AND native learned EOS, tracked by family/length, training/held, seed, A
retention. Also track first and two-token accuracy, early EOS and budget
exhaustion. A small deliberately controlled panel cannot establish language
competence or a mathematically verified dynamical attractor basin.

## Native physical and coordinate interventions

- Dendritic `balance`: subtract a bounded multiple of the per-neuron branch
  mean, redistribute positive residual toward actual contrast and cap the
  sum of nonnegative branch drive to its stock per-neuron value. This caps
  unweighted drive, not weighted somatic current, spikes or metabolic energy.
  `center` is the native tonic-subtraction comparator. All branch drive and
  threshold interventions require exact owner, active typed grant, existing
  physical afferent support. No synthetic event or plateau is created.
- Contrast threshold: branch threshold may be lowered up to 12 mV from
  supported actual raw projection and previous observed native plateau duty;
  actual ignition still requires the native membrane comparison. No answer
  feature enters the threshold. Existing D1–D7 specialization remains active.
- Signed diagonal Walsh phase frame at the existing native decoder-input
  feature boundary, with observed prefix position (code saturated at 7) and
  known signed D3/D4 or D6 type; unknown types use neutral code. Even axes
  use position only; odd axes use position plus role. Orthogonal, symmetric,
  norm preserving; the same adjoint is used on the native learning path.
  Frame binding includes actual observed position and exact owner; prediction
  ticket stamps the frame identity and rejects mismatched credit; no changes
  to token logits, vocabulary, selection, or physical history. The `frame`
  comparison measures coordinate addition, not every full-factor effect.
- Local credit extends Wave 4 actual native Mesh and branch receivers and
  maintains bounded phase/role/position anchor vectors. At the native readout
  receiver, competing anchors with absolute cosine greater than .35 propose
  conflict separation; total change from current feature is bounded to .25
  current norm and final proposal norm cannot exceed the native proposal.
  Closure is a teaching-only phase in the anchor bank. There is no closure
  hint or anchor readout during scoring.
- D7: actual SLL checkpoint-compatible optional eligibility state, bounded to
  128 anchors and 32 previous query entries. Write only after successful
  native prediction/teaching. Query vectors and measured query-time amplitude,
  not answers or targets; exact known source/model or same-role query cosine
  >=.85 and unique margin >=.15; stale owner/source/model and revoked or unknown
  D7 abstain. Reinstated amplitude capped .5. Native state validation and
  rollback; does not yet demonstrate independently persisted durable CA3
  memory or relational generalization. State is opt-in and absent by default.

## Causal localization and limitations

On the full arm after B, inspect the same trained B swapped-role pair and
same exact frozen owner under (off, balance) x (adaptive threshold off/on) x
(native fast ALIF release off/on), plus centered drive with release: 18
actual native onset diagnostic contexts; record raw D1–D7, branch drive and
plateaus, formal L5, legacy deep L5+L6, Mesh population, raw and framed
features, native top scores/winners, actual tick chemistry. Restore exact
full before-image after each. This tests where contrast is attenuated, not
whole-sequence robustness or energy equality. Then independently replay a
native final A+ lesson with full, mesh-off, basal/apical-off, readout-off,
D7-off under the same frozen owner. Compare actual native receiver writes;
restore exact post-B image after each. These are local teaching ablations,
not separate trained acquisition arms. No claim of isolated generalization
benefit of any individual full factor from those local interventions.

## Reproduction

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python experiments/knowledge_core_unification/hmce/wave5/native_sequence.py \
  --out wave5_native.jsonl --seeds 8311 8317 --modes full frame wave4
python experiments/knowledge_core_unification/hmce/wave5/analyze.py \
  wave5_native.jsonl --out wave5_analysis.json
```
