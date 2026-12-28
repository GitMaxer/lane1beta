# Frontier 02.6 — Adaptive Synaptic Consolidation

Research-only, bounded native gain adaptation on a fresh disposable Flat.
Never alter the active organism, saved master, production runtime, language
outputs, true teaching targets or physical credit. Stacked on Frontier 02.5.

## Completed evidence motivating the new mechanism

[02.5 native run 52384444378](https://github.com/GitMaxer/lane1beta/actions/runs/52384444378)
isolated zero-tick native registration: counter-only 0, stock registry
4.697223, readout-only filter 3.927005, joint TDR/readout filter 0.
All existing weights and decoder projector unchanged, full 50,257 Mesh IDs,
new column initially zero. However, after actual one-pair B learning, stock
old drift 8.791286, joint quarantined old CONTINUE eventless (ratio unavailable),
joint released 5.359487; A 7/8 and B 0/8 for each, no physical STOP credit.
Every candidate rejected and restored, address stayed quarantined. Allocation
is one cause, not the complete physical-plasticity problem.

## Mechanism and limits

Native Flat chooses `_language_learning_gain()` after each physical token
window. It passes that value to the actual `SpikingLanguageLoop.learn` as
`task_modulation`, and the minimum of the two token gains multiplied by
`quality_reward_hint` to `imprint_response_batch_vectorized`. The SLL receiver
uses modulation for router/apical/temporal/mesh/projector learning paths.
Apply one role-independent multiplier to the native gain, never boosting it
or overriding the zero physiological gate. Keep local event and neuromodulator
receipts, actual native credit assignment and nonlinearity. The gain is a
bound on the input to these receivers, **not** a proved linear bound on
realized updates. Earlier cortical tick plasticity, hippocampal learning,
reward, eligibility, event thresholds and other state changes still execute
as native code. No blanket synapse freeze, target-specific routing, post-hoc
weight interpolation, manufactured losses/events, or output decoder mask.

### Bounded adaptive rule

`g = alpha * g_native`, `alpha in (1, 0.5, 0.25)`.

1. Start with factor 1 and the joint address quarantine throughout training.
2. Measure the complete (candidate) native state under the **same** quarantine
   and after removing only the scoped context hooks (released readback).
3. Restore the exact pre-B exported owner and RNG before judging. Verify
   actual gain transmission at both role-specific SLL calls and the
   shared native dendritic batch; actual target writer, vocabulary, role
   credit, unchanged terminal state across readbacks.
4. Accept research qualification only if both endpoint gates pass: fixed
   old maximum ratio <= 1 on all 528 constraints, physical training credit
   for CONTINUE and STOP, both new teacher roles eventful and non-regressing,
   total role NLL improvement >= 1e-6, native allocation/writer and release
   evidence valid. Missing or eventless observations are refusals, never zero.
5. On rejection and exact restore, try the next smaller factor from the same
   original owner; stop at first successful factor (largest of tried), or
   exhaust the three predetermined values. A rollback mismatch hard-stops.
   No monotonicity assumption and no adaptive change to panel or budgets.
   Even a passing candidate is not committed; no production promotion.

This policy uses no heldout or decoded free response to select the factor.
Free retention remains an independent report, not a way to tune the gate.
The approach is wave-level backoff, not a learned per-synapse regulator.

## Predeclared test design

- Exact 02.5 reviewed runtime hash, GPT-2 BPE hash pair, seed 1885, fresh
  native Flat 4x256 with 50,257 ordered Mesh IDs. Same three waves x 12
  A acquisition pairs, fixed lexically varied A/B panel; require A 8/8,
  newly exact A heldout and exact raw same-owner A repeat. No seed retuning.
- Two old training cases `A-train-0-black`, `A-train-0-white`, both roles
  (264 constraints each). Each independently anchored to the exact pre-B
  owner with unchanged evaluation flags. Combine by concatenating fixed
  rows, not averaging; if either unavailable, whole panel unavailable.
  B is `B-train-0-purple`, genuinely novel readout address. A second
  anchor is a deliberately increased requirement relative to 02.5.
- Maximum three physical trials, same one-pair training scope (spiking,
  dendritic, hippocampus), same source origin, joint quarantine. All
  actual native gain and writer receipts, physical update/tick counts,
  new teacher role-specific status/loss, and old per-case drift reported.
  Read both contextual views on the same terminal state. Free A/B 8+8
  (released readback only, native full-vocab) report per-case decoded
  response, eventless decisions and physical ticks for each attempted
  factor. No quarantined free A/B panel in this experiment; no full B
  schedule, heldout selection or independent multiseed claim.
- Controlled native 32-ID seam (seed 761, same 02.5 pretraining omission
  of ID 30) reruns three actual physical one-pair lessons from identical
  origin to verify gain transmission including equality of the first
  physiological gain before attenuation. Not a real-language or credit
  efficacy test. Eventless credit is reported and never manufactured.
- Contract tests check exact gain scaling, native receiver identity,
  batch consistency, missing/zero/nonfinite evidence, conjunction of
  independent anchor panels, bounded backoff, no trial after terminal.

## Execution

```
PYTHONPATH=. python -m unittest discover -s tests -p test_frontier_consolidation.py
PYTHONPATH=tests:. python -m tools.probes.frontier_consolidation_native --fixture
python -m tools.probes.frontier_consolidation_native --assets /disposable/assets
```

Dedicated `.github/workflows/frontier026-native.yml`: single CPU job,
3.5 GiB RSS guard, 180 s fixture / 1200 s full wall bounds, public
BPE assets only; no master/checkpoint access. Prior and new contracts,
source qualification, physical seam, full test, aggregate log artifact
including refusals. Honours Windows `limited_run.py` requirements by
not launching on the user's Windows machine. No raw state arrays or
private state/checkpoints uploaded; evidence only from synthetic cases.

## Interpretation and next gate

A complete ladder with no qualified factor is a valid negative result,
not proof that arbitrary smaller gains cannot work. If physical credit
remains eventless independent of tested gains, localize the CONTINUE-to-STOP
physical transition under the quarantined view rather than attenuating
indefinitely. If a candidate qualifies, validate independent seeds, full
B waves, A/B free retention and causal-path gates before deployment.


## Completed native result (2026-12-29 EET)

[Run 52394955062](https://github.com/GitMaxer/lane1beta/actions/runs/52394955062)
([aggregate evidence](https://github.com/GitMaxer/lane1beta/actions/runs/52394955062/artifacts/18090769226))
completed on `d5b8323ca45c90058d4ab8e86de5b698df404499`: 60 contracts and 14 subtests, three native
32-ID gain-transmission arms, full 50,257-ID run 520.09 s / 989.5 MiB peak.
A acquisition 8/8, all four heldout newly exact; fixed 528 constraints.
All three factors verified actual SLL and dendritic batch gain, real target
write, 10 ticks, one SLL update, two dendritic updates, one hippocampal
episode per arm. Physical CONTINUE yes, STOP no in every arm.

| Factor | Dendritic batch gain | Quarantined old | Released old ratio | Released A | Released B |
|---|---:|---|---:|---:|---:|
| 1 | 2.063495 | unavailable (both old CONTINUE) | 33.360929 | 7/8 | 0/8 |
| 0.5 | 1.031748 | unavailable (both old CONTINUE) | 32.162466 | 7/8 | 0/8 |
| 0.25 | 0.515874 | unavailable (both old CONTINUE) | 31.562929 | 7/8 | 0/8 |

All new CONTINUE teacher reads eventless. Released old violations 356
per arm, worst A-train-0-white CONTINUE full-vocab margin. All rejected,
pending address remained quarantined, no installed candidate, exact
pre-B restoration. The combined two-anchor ratios are not comparable
as if they were the 02.5 single-anchor ratios. Smaller gains attenuated
the input but did not solve physical observability or retention.
Representation diagnostics (Frontier 03.1) will separately investigate
upstream semantic geometry; causality of representation failure is not
established by these results. The CONTINUE-to-STOP transition remains
an open physical mechanism.
