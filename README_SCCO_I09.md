# Ziwago SCCO I-09 — Physiological Memory Availability

Additive experimental release on I-08. No host files, existing SCCO files, checkpoints, or trained decoder are modified. No new behavior-controlling path. Corpus evaluation is offline replay of the exact two I-08 recordings, not a new independent corpus or new host run. The two hosts saw the same 60 held-out documents; there are 120 predictions, not 120 independent documents.

## Mechanism

`ziwago/scco/availability.py` implements a cold, frozen, single-stream replay for independent first-level SEM only. Each slot is observed at a prediction prefix in three distinct ways:

- **Opportunity**: an ordered distinct source/target pair is present within the actual bounded, rotating TDR selection and time window. This is measured before the chemical pair gate. It is not a measure of all potential pairs in the original host stream.
- **Qualification**: at least one pair in that window reaches the existing pair gate `q >= .18`. This is not sufficient for a somatic spike: the effective membrane threshold, refractory state and conductance still matter.
- **Expression**: an emitted SEM spike at a tick with a matched opportunity. Count distinct committed prefix windows, not the number of repeated spikes. Silent windows are counted independently. No outcome target or future frame enters exposure measurement.

`AvailabilityPolicy` defaults: at least six opportunity windows, at least four expressed windows, expression/opportunity ratio >= .6 and at least four silent windows, independently on fit and validation. These are engineering pilot thresholds, not statistical guarantees. Low exposure, low expression and insufficient contrast are separate deferral reasons. A constant firing feature is deferred for lack of contrast, not called harmful. The `qualified_choose` wrapper invokes the existing I-08 forward selection only for eligible candidates, with the original full chronological fit/validation datasets and minimum NLL gain .015 nats. A candidate that was tested but not selected is distinct from a deferred candidate; it is not proven intrinsically useless, particularly with competing or redundant candidates. The original trial graph remains unchanged. This returns a cold proposal and status list; there is no automatic persistent deferral queue, eviction or live graph alteration. Source graphs remain in `results/corpus_credit_08.json`. Do not call `cold_consolidate` on the selected list alone if deferred trial contacts must remain available for future review; retain the scout separately.

`AvailabilityReplay.observe` is an isolated diagnostic call; direct `step` is prohibited. It preserves inherited snapshots and rollback, and clears ephemeral measurement fields even on exceptions. Only virtual branches may replace release by one, separately for BSSC or SEM. ATP/ADO in the host are never modified. The interventions keep the recorded thresholds, inhibition and coincidence factors unchanged, so they are not fully neutral chemistry. They are nonphysiological counterfactuals, not an operating mode recommendation. Base and SEM release are decoupled only inside the diagnostic. No replay branch writes into the source scout. A replay with actual chemistry exactly reproduces the existing frozen I-08 graph and binary frames, and SEM-only intervention has identical base frames.

## Experiment A — controlled suppression and reassessment

Five new seeds (719, 823, 929, 1031, 1151), two conditions, each a continuous 160-episode trajectory with four 40-episode phases: fit, early validation, later validation, final test. Identical event schedule between paired conditions. Three **manually installed** first-level contacts (two informative, one frequent constant distractor), conductance 1.65; BSSC edges 3.0. No claim of acquisition from empty graph in this experiment. Each prefix comprises a source event, two quiet ticks, and target event; the decoder uses only the final prefix frame. The binary label arrives after that frame in the ledger. Chemistry imposed externally: normal ATP=.95/ADO=.05; fatigue ATP=.70/ADO=.30 only in the first validation phase of the fatigue condition. Fit and final test are normal in both conditions. No reset inside a trajectory. Early selection uses phase 1 fit and phase 2 validation; reassessment uses the same phase 1 fit plus **new** phase 3 validation; phase 4 is held out for both. In each protocol a fresh linear head is fitted only on its respective fit+validation receipts, then scored on phase 4. No new evidence from phase 4 enters either proposal. Replaying a full trajectory for diagnostic scoring does not change the frozen graph. Both protocols see the same independent final test of 200 predictions across the five fatigue trajectories.

Fatigue: all 400 opportunities (summed over contacts and five validation trajectories) satisfy the pair gate but produce zero spikes, versus 400 in normal/recovered validation. Base events remain 800 in both. All 15 trial contacts deferred in fatigue, including ten informative contacts. No graph destruction. After recovery, five informative contacts (one per seed) selected, five alternative informative contacts tested but not selected, five constant distractors still deferred for lack of contrast. Final test: early gated head 50%; reassessed gated head 100% (200/200); full three-contact head 100%; fixed last-frame BSSC 50%. Normal control 100% even on early validation. This is a demonstration of safe reassessment, not accuracy superior to ordinary FEC under sufficient expression or to a full-history decoder. The two phases represent deliberately imposed fatigue/recovery, not autonomously generated sleep.

## Experiment B — causal release interventions on real recorded host flow

12,960 recorded physical ticks from I-08 seeds 1237 and 1423, 52 base ports, eleven frozen independent candidate contacts per host, 80 fit/40 validation/60 test windows per host. Four replay modes, each mode refits its own diagnostic head on its training windows; comparisons are post-hoc on already studied data. All modes preserve the fixed scout graph. Actual replay matches I-08. No target information from the third token enters the prefix, no test used to choose the candidates. These are limited six-class next-token predictions, not full vocabulary generation.

| Release mapping | SEM events (test, all ticks) | SEM events (test, prefix only) | Base events (test) | All-candidate test accuracy | Gated test accuracy |
|---|---:|---:|---:|---:|---:|
| Actual | 0 | 0 | 2213 | 16.67% | 16.67% |
| SEM release only = 1 | 72 | 39 | 2213 | 17.50% | 16.67% |
| BSSC release only = 1 | 1 | 1 | 11560 | 20.83% | 21.67% |
| Both releases = 1 | 547 | 366 | 11560 | 20.00% | 21.67% |

SEM-only neutralization restores spikes at all 72 observed test pair opportunity-ticks with the same base flow (counts sum contacts/ticks). The upstream BSSC intervention increases opportunities to 547 but almost none fire with actual SEM release. Both factors contribute. Pair qualification counts alone would miss the problem: in actual test all 72 opportunities pass q>=.18 and none fire. Low expression depends on threshold, conductance and history, not solely on q gate. The one-layer counterfactual specifically implicates the release mapping within this fixed graph, not the cause of host fatigue. Most candidates have insufficient validation opportunities; all 22 actual candidates deferred (21 insufficient exposure, one insufficient expression in validation). In either SEM-neutral branch one candidate is eligible and tested but not selected; 21 still deferred. No candidate selected in any mode. No reliable language improvement. Lexical I-08 baseline 26.67% on these same documents, higher than all gated variants. No increase to operating receptor gains is proposed on these data.

## Experiment C — original physiology model, isolated recovery

Use `OrganismPhysiology` from the actual host implementation, initialize just zonal ATP/ADO from the final recorded I-08 chemical snapshots; all other fields fresh. Four conditions per seed: zero imposed load awake or requested NREM, constant mean of the last 240 recorded `zone_load` vectors awake or requested NREM. No calcium contribution, no cortical dynamics or replay; no actual host continuation. Advance original physiology for 6000 model ms in 100 ms calls (internal integrator retains its own substeps). Mean release derived from actual simulated ATP/ADO, not artificially reset. At 6000 ms: awake zero load .6455; requested NREM zero load .9089; awake continued load .1639; requested NREM continued load .3881. Both NREM low-load trajectories returned to awake; both high-load NREM trajectories remained NREM. This validates the model's recovery under prescribed load only. Real sleep load, actual wake readiness, SEM expression and language accuracy after natural sleep are not demonstrated. The next experiment should use real whole-organism recovery and fresh language documents; no zero-load assumption for actual cortex.

## Reproduction

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python run_availability_09.py --motif-only --workers 3
python run_availability_09.py --corpus-only --workers 2
python run_recovery_09.py
python summarize_09.py
```

The full release includes previous records; patch assumes I-08 and its recordings. Test-only PyArrow fallback is inherited; no corpus reading required here. Results: `motif_09.json`, `corpus_09.json`, `recovery_09.json`, `summary_09.json`, `tests_integration_09.txt`. Eight new unit tests verify measurement boundaries, classification, baseline equivalence, isolated release intervention, zero release, snapshot rollback and validation. 82 tests passed in total. No trained large checkpoint, GPU, actual dialog, online REC integration, adaptive receptor learning, or full-runtime sleep experiment. These remain future work.
