# Wave66 — Native results (2026-12-29)

**Outcome: reproducible diagnostic, no retention release.** Both CPU jobs passed.
This records the predeclared Wave66 protocol, not a new experiment or a change
to the organism. The two seeds share the same small corpus/panels; outcomes
across seeds and endpoints are repeated measurements, not independent samples.

## Provenance

- Tested commit: `2cc8b3e9b7a40cb195804d11fc24d5baa53fc879`
- Research branch: `research/wave41-neurotrust-causal-atlas`
- [GitHub Actions run 52420449793](https://github.com/GitMaxer/lane1beta/actions/runs/52420449793)
- Jobs: [primary 162154770515](https://github.com/GitMaxer/lane1beta/actions/runs/52420449793/job/162154770515),
  [replication 162154770064](https://github.com/GitMaxer/lane1beta/actions/runs/52420449793/job/162154770064).
  Both logs: 47 kernel/observer tests passed and 1 entire native experiment passed.
- Native artifact ZIPs downloaded and SHA-256 verified against Actions metadata:

| Artifact | ID | SHA-256 |
|---|---:|---|
| wave66-native-primary | 18103356766 | 1ba6fc5769fd9164919213c190613d72f1958ad4ea354a84756fd531423d994d |
| wave66-native-replication | 18101698295 | 1396ada4bd92881649655c075d0f7e7ca396233f36e0187887104734747e6cee |

Sources: `primary.json` and `replication.json` in the respective ZIPs;
`arms.fixed.readout_coupling.experiment.capacity_branches`,
`cycles[*].readout_coupling`, `variants[*].comparison`. Exact recall counts
use the native panel's `status == "correct"` by split. Each seed has 4 training
cases (2 families) and 6 protected cases in disjoint families.

## Physical schedule and retention

| Metric | Primary (19/20) | Replication (29/30) |
|---|---:|---:|
| Physical experiment ticks | 560 | 560 |
| Executed speculative evaluation ticks | 8258 | 9150 |
| Matched retention cycles | true | true |
| Exact source restoration (outer + experiment) | true | true |
| Retention release / automatic policy selection | false | false |
| Common acquired exact train / protected | 1/4, 0/6 | 0/4, 0/6 |
| Residual-observe trained exact train / protected | 3/4, 0/6 | 2/4, 0/6 |
| Awake-hold train exact by cycle | 2,3,2,2,2,2 | 0,2,2,2,2,2 |
| Strict post native replay L1 (cap 0.20) | 0.123631138 | 0.138734147 |
| Specificity post native replay L1 (cap 0.20) | 0.119456910 | 0.115298650 |
| Specificity fresh post L1 | 0.071142787 | 0.051494230 |
| Specificity fresh support L1 | 0.003613419 | 0.015359323 |
| Support / total fresh mass | 4.834% | 22.975% |
| Strict post train exact by cycle | 2,3,3,2,2,2 | 0,2,2,2,2,2 |
| Specificity post train exact by cycle | 2,3,3,2,2,2 | 0,2,2,2,2,2 |
| Protected exact across all those cycles | 0/6 per panel | 0/6 per panel |

All physical/capture contracts passed on both seeds; equal cap and realized
mass are different notions. The specificity arm transferred 3.38% and 16.89%
less L1 than strict, respectively. Neither shows a final exact-recall gain
over the awake control or over strict. No claim of equivalent quality or
superiority at equal realized mass.

## Endpoint certificates and interventions

| Seed / cycle | Actual cumulative native L1 | All reversible contacts | All reversible net L1 | Exclusive fresh-post contacts | Exclusive fresh-post net L1 |
|---|---:|---:|---:|---:|---:|
| Primary 1 | 0.0333333295 | 230 | 0.0333333295 | 32 | 0.0082649998 |
| Primary 6 | 0.1194569101 | 314 | 0.1194569101 | 0 | 0 |
| Replication 1 | 0.0333333318 | 277 | 0.0333333309 | 28 | 0.0090699904 |
| Replication 6 | 0.1152986498 | 292 | 0.1152986479 | 0 | 0 |

All four intact repeats matched the entire original panel, all rollbacks
restored the exact endpoint, and every touched contact was certified with
nonzero net change (zero observed between-capture discontinuities, endpoint
mismatches and certified zero nets). All reversible L1 matched actual cumulative
L1 within floating-point tolerance. Each seed tracked 16,384 cells. Origin
overlap prevents an exclusive fresh-post intervention at cycle 6: this is
a null dose, not evidence that fresh-post plasticity has no effect. Cycle 1
has nonzero exclusive doses on both seeds, with no measured selected-token,
score or event change.

Each entry below is **changed / comparable** at the aligned actual selected
prefixes, not a comparison of distributions at diverged prefixes. Aggregate
denominators are repeated prefix observations across both seeds and cycles 1/6.

| Boundary | All replay slow undo | Token cues off |
|---|---:|---:|
| Query hash | 0/40 cases | 0/40 cases |
| Preparation direct recall IDs | 0/40 cases | 0/40 cases |
| Context receipt | 0/114 | 111/111 |
| Presented mesh input | 0/114 | 78/111 |
| Physical receipt | 2/114 | 71/111 |
| Event availability | 0/114 | 0/111 |
| Readout features | 3/114 | 74/111 |
| Raw score hash | 3/104 | 74/103 |
| Argmax ID | 0/104 | 6/103 |
| Committed decision | 0/114 | 6/111 |
| Response | 0/40 cases | 6/40 cases |
| Newly exact / lost exact | 0 / 0 | 0 / 0 |

Cue-off has 3 intact-only and 7 intervention-only prefixes excluded from
aligned comparisons. For all-slow undo, 10 raw score/argmax observations
were unavailable because both traces did not have a mesh event; cue-off has
8 unavailable. A missing score is not a zero score or an unchanged score.
The combined fresh-post-undo + cue-off arm has the same comparison counts as
cue-off, and the conditional fresh-post effect under cue-off has no observed
changes (118 common prefixes, 108 score-comparable, 40 cases; cycle 6 is a
null exclusive dose). All variants preserve native exact status.

At cycle 6, undoing all 314/292 contacts changes physical receipts 1/30 and
1/34, respectively, and raw mesh scores 0/30 and 3/34; yet argmax,
committed decisions and responses never change. The effect is detectable
but sub-decision in the replication fixture. At cycle 1 all-slow undo changes
none of the measured readout boundaries.

## First fault localization (intact, before any intervention)

| First reference-prefix outcome | Primary cycle 1 | Primary cycle 6 | Replication cycle 1 | Replication cycle 6 | All case-endpoints |
|---|---:|---:|---:|---:|---:|
| Wrong raw content argmax | 5 | 5 | 5 | 8 | 23 |
| Premature EOS argmax | 3 | 3 | 0 | 0 | 6 |
| No mesh event | 0 | 0 | 5 | 0 | 5 |
| Reference closure committed | 2 | 2 | 0 | 2 | 6 |

The final endpoint has native events on the aligned prefixes, but 16/20 first
faults are wrong content or premature EOS. The main observed limitation is
native discrimination/closure, not search selecting a different token than a
correct argmax. No missing-event problem remains in this particular cycle-6
panel; the replication's early event problem still matters. Cue-off changes
the context receipt first for all 40 case-endpoints and changes scores/answers
without generating any new exact cases. This is sensitivity to the two
existing token-level cue actuators, not evidence that all hippocampal
processing is essential or that a cue is correct.

## Decision and next research stage

Do not raise replay budget or promote the policy on the basis of L1.
Wave66's slow-only undo holds the current fast compartment, tags, scaffold,
queue and physiology fixed. It cannot establish the complete no-replay
trajectory or rule out a delayed retention benefit. In fact native capture
adds actual delta to `w_slow` and subtracts it from `w_fast`
([replay_qualification.py:43–54](https://github.com/GitMaxer/lane1beta/blob/2cc8b3e9b7a40cb195804d11fc24d5baa53fc879/ziwago/scco/replay_qualification.py#L43-L54)),
while the effective conductance is the sum multiplied by mask, u_syn and
stp_gain ([synapse.py:765–780](https://github.com/GitMaxer/lane1beta/blob/2cc8b3e9b7a40cb195804d11fc24d5baa53fc879/ziwago/core/synapse.py#L765-L780)).
Redistribution between fast and slow at capture, physiological gating,
silent presynaptic paths and insufficient decoder margins are hypotheses,
not established explanations for the weak observed coupling.

**Proposed Wave67 — Compartment-Coupled Replay & Effective Readout Sensitivity**

1. Log signed actual fast and slow movement at the native capture boundary;
   reconcile total/effective conductance, clamp losses and origin overlap.
   Track signed origin contributions separately, rejecting uncertain
   mixed-origin counterfactuals rather than asserting exact restoration.
2. Observe effective weight, presynaptic activation and actual gated drive at
   the same selected prefixes, without scripted spikes or a surrogate decoder.
   Distinguish a dormant connection from transmitted subthreshold current,
   spike/event differences and insufficient decoder margin.
3. At matched awake endpoints compare certified slow-only, fast-only and
   paired two-compartment interventions, reporting null doses and exact
   rollback. Add a predeclared longer physical retention horizon with natural
   decay and matched controls, not synthetic fast clearing.
4. Evaluate correct-content vs competing-token and EOS margins from the actual
   logits offline; targets must not enter free generation, replay selection or
   tuning. Require matched repeat, observed displacement and denominator
   coverage on both seeds before proposing a learning-rule modification.

No new Wave67 implementation or guarantee of improvement in this report.
