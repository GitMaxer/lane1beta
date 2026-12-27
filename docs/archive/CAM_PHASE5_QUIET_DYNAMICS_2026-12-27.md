# CAM Phase V — native quiet settlement and bidirectional fast-state intervention

**Status: synthetic native scientific diagnostic; no G3 acceptance, no production deployment.** Parent `684749a` (CAM Phase IV). Phase IV observed posttraining refractory fractions of roughly 0.41–0.75 after exposure-matched recovery training versus 0 in the ordinary training arm. It also found that selective recovered EOS credit without content-credit suppression reduced premature EOS but did not solve silent onset. The questions in this phase are distinct: can a *real zero-sensory physical tick* settle the posttraining state, is refractory clearance causally involved, and does it actually improve free content plus EOS?

## Implementation

`cam_quiet.py` implements an immutable `QuietPolicy`: a fixed time budget or a preregistered target-blind readiness criterion. It advances the original native `IntegratedOrganism.tick` with a zero external sensory vector and `token_event=False`, not a reset, synthetic clock or skipped elapsed time. It requires a quiescent awake read-only evaluation owner with no external sleep callback. Cortical feedback, chemistry, routing, recurrence and spontaneous spikes remain native; zero sensory input is **not** a guarantee of neural silence. No inference decoder or supervised learning step is invoked during settlement. Each quiet tick must advance both native clocks by exactly one and return its actual source-tagged frame, with no plastic mesh eligibility. If physiology leaves awake phase, reject the arm rather than force wake. The named native stable owner slots, cortical fast/direct weights, dendritic and PC weight banks, hippocampal weight banks, episode/source records, replay event count and queue count are fingerprinted before and after each settlement. These are explicit protections, not an assertion that all dynamic memory state or semantic retention is identical.

The controller stops before a tick whenever `max_z (# refractory cells in zone z / # cells in zone z) <= 0.10`, the phase is awake and all zone ATP exceed the native energy threshold. Otherwise it proceeds for at most 8 real ticks. Fixed durations 0,1,2,4,8,16,24 are measured separately; the criterion is not fitted to held-out answers and does not guarantee readiness for speech. The cap and threshold are research inputs, not default production settings. Native ordinary fast-adaptation release remains enabled for all free evaluations. One-window inference recovery is also independently evaluated at quiet0 and after the adaptive criterion.

`cam_quiet_frontier.py` verifies a private exact trace anchor (owner, state/RNG/source, clock) and identical outer evaluation before-states. Each arm rolls back the full posttraining runtime and every independent case starts from the same prepared anchor. The **actual measured settlement cost** is one setup per arm; the report also computes its cost if repeated for every request. Family-balanced onset and paired per-case rescue/loss are descriptive, not selection or deployment. `cam_eos_opportunities` from Phase IV continues to score only actually reached legal free prefixes. A fixed cap is not a forced EOS.

### Separate counterfactual, not a proposed neuron reset

First capture original fast tensors `R0=(refr)` and `V0=(v_s,v_d,v_a)` from the exact recipient. Capture `R1,V1` after its own actual one-tick zero-sensory trajectory, never from another seed or label. At the original anchor, exchange only R, only V, or both with their physically observed donor; no physical time advances in that counterfactual. Conversely, reproduce the actual one-tick trajectory exactly, then restore only original R, only original V, or both. The full runtime hash with only the exact selected tensor paths omitted must be byte-identical across the exchange; other runtime data, learned owner witnesses, clock and source remain intact. Each arm restores the exact original anchor after free generation. Because state exchange is a nonphysical counterfactual, neither it nor its apparent onset improvement is permitted as a live inference mechanism. The forward contrast tests sufficiency in the old state and reverse contrast tests necessity on the rested background; both are contextual causal controls rather than universal physiological laws.

For passive clearance in the existing native neuron clock, `r(t+dt)=max(0,r(t)-dt/tick_ms)`, but active neurons can acquire new refractory time. Measured quiet trajectories therefore need not be monotone. The decision-bearing event remains the actual fresh zonal Mesh winner, not a voltage threshold or a nonzero recurrent residue. Let `A` be eventful first decision, and compute paired `delta A` between original and intervened states. The EOS margin and legal opportunity counts are from actual native free token decisions, and the final correctness metric requires exact accepted content plus learned EOS.

## Reproduction

```sh
python -m tools.probes.cam_native_phase5 --seeds 17 31 53 --ticks 0 1 2 4 8 16 24 --training ordinary active hold_eos --out phase5.json
python -m pytest -q tests/test_cam_quiet.py
```

Private, already paused, explicitly disposable local receiver (do not upload checkpoint/receipt or private cases):

```sh
python -m ziwago.research quiet --factory trusted_local:paused_receiver --anchor private.pt --anchor-receipt private.json --cases independent_cases.json --ticks 0 1 2 4 8 16 24 --adaptive-cap 8 --refractory-target .10 --tokens 16 --physical-ticks 16384 --seconds 300 --disposable --out private_quiet.json
```

Use `--no-counterfactuals` to measure only physical strategies. Cases: JSON array of `{case_id, family_id, prompt, accepted: [canonical, ...alternatives]}`. The G3 checkpoint, production training, and default generation remain untouched.

## Results — three seeds, same source and fixed data

Seeds 17, 31, 53. Three training arms (ordinary, matched recovered active, matched recovered hold-EOS), each with three synthetic pairs/eight training targets. Three seeds × three posttraining anchors × 16 policies × four held-out prompt exposures = **576 independently restored native free rollouts**. Nine source/anchor-verified frontiers, 3,812 measured quiet+free physical ticks (excludes the fixture training/pilot). Four prompts in three semantic families repeat across seeds; do not treat them as independent language families. Source SHA256 `c8839e510885708e9366353474da3a0fff7de0d4923674b9609c76c016210640`. All exact restoration, named protected-owner and counterfactual complement checks passed. Full raw receipt: [`cam_phase5_quiet_dynamics_2026-12-27.json`](cam_phase5_quiet_dynamics_2026-12-27.json), `fixtures[].arms.*.frontier.arms.*`, including per-tick physiology, source hashes and every raw native output. The counterfactual arm's `settlement.after` is the state *before* swapping; `counterfactual.after` is its actual prepared state.

### A. Physical recovery, not artificial spike activation

Each table cell: eventful first decision / 12 case-seed exposures; exact native correct content **and EOS** in parentheses.

| Physical strategy | Ordinary trained | Recovered active | Recovered hold-EOS |
|---|---:|---:|---:|
| 0 quiet | 12 (0) | 4 (0) | 4 (1) |
| 1 quiet | 12 (0) | 12 (0) | 12 (2) |
| 2 quiet | 12 (0) | 8 (0) | 8 (2) |
| 4 quiet | 12 (0) | 8 (0) | 8 (2) |
| 8 quiet | 12 (0) | 12 (0) | 12 (2) |
| 16 quiet | 12 (0) | 8 (0) | 8 (1) |
| 24 quiet | 12 (0) | 9 (0) | 9 (2) |
| Adaptive refractory criterion (≤8 ticks) | 12 (0) | 12 (0) | 12 (2) |
| 0 quiet + inference dwell cap 1 | 12 (0) | 12 (0) | 12 (2) |
| Adaptive + inference dwell cap 1 | 12 (0) | 12 (0) | 12 (2) |

Adaptive selected **0 ticks for all three ordinary-training anchors** and **one real tick for all six recovered-training anchors**, satisfying the preregistered maximum per-zone refractory and ATP criterion each time. It rescued all 16 originally silent recovered-training case-seed exposures (8/24 → 24/24) without delaying ordinary-training cases. Across all three groups eventful onset changed 20/36 → 36/36. Per-request modeled cost in the active recovery arm: 60 aggregate ticks adaptive versus 64 with no quiet + inference dwell cap 1; hold-EOS: 64 versus 68. The difference is 4 ticks across 12 requests each, with the same observed completion counts. Measured setup costs are distinct; see raw reports.

The quiet tick was not generally silent. One-tick source spike counts for ordinary trained seeds were 75, 74, 48; for both recovered-trained arms 0, 0, 1. In recovered arms, initial global refractory fractions 0.750, 0.746, 0.406 became 0, 0, 0.012, and max per-zone values became 0, 0, 0.023. At longer physical intervals firing can restore refractory state and other dynamic conditions change: e.g. four quiet ticks left near-zero refractory in recovered seed 31, yet its onset failed for all four prompts; 24 ticks lost three of four onsets in seed 17. Thus merely reaching low refractory fraction at a much later time is **not** a sufficient language readiness test. There is no monotone wait-until-better claim.

### B. Bidirectional causal evidence for refractory state

All 24 recovered case-seed exposures (active + hold-EOS), with the same genuine full decoder and no inference recovery:

| Intervention | Eventful onset / 24 | Exact completed / 24 |
|---|---:|---:|
| Original posttraining state (physical clock unchanged) | 8 | 1 |
| Original + observed donor refractory tensor only (nonphysical) | 24 | 2 |
| Original + observed donor membrane tensors only (nonphysical) | 8 | 1 |
| Original + both observed fast-state fields (nonphysical) | 24 | 2 |
| Actual one quiet tick | 24 | 2 |
| One quiet tick + restore original refractory tensor (nonphysical) | 8 | 1 |
| One quiet tick + restore original membrane tensors (nonphysical) | 24 | 2 |
| One quiet tick + restore both (nonphysical) | 8 | 1 |

The isolated state changes pre-decision are exact and use same-owner physical donor observations; other full-runtime bytes were checked. This supports a **contextual causal refractory mechanism**: removing the measured posttraining refractory state explains the eight recovered silent onsets in each recovered train arm, while swapping membrane potentials alone does not. Reintroducing refractory state restores the silence on the original failure cases. It does not show that refractory state is the sole cause of all later silence. On the ordinary trained group, inserting the naturally acquired one-tick refractory tensor into its original state induced eight silent onsets (12→4); this adverse direction further motivates the zero-delay criterion when the owner is already ready.

### C. The remaining EOS problem is independent of restored onset

In recovered active training, after one quiet tick all 12 continuations became eventful but all 12 selected immediate EOS (0 exact completions, no legal-stop opportunity was reached). In the recovered hold-EOS training arm the same physical strategy reached and correctly selected learned EOS twice (2/12; ten other prompts prematurely output EOS). Native completed answer was literal `predictions`, on reserve-apical for seeds 17 and 53; this is one repeated toy family, not a broad knowledge improvement. The ordinary baseline still had 0/12 correct+EOS. No production learning policy, memory reset or EOS/logit suppression is warranted by this result. The next frontier should improve native stop/continue separation against independent content families without increasing lost delivery; real G3 and retention remain unverified.

Validation on the cloud CPU: 13 new Phase V tests (201 CAM tests total), selected CPU contract gate plus all CAM tests **3088 passed, 8 skipped, 15 subtests passed**. Python compilation and exact source-receipt binding passed. GitHub CI includes a bounded one-seed Phase V fixture and uploads its receipt. No default core physiology, training, or generation source was modified in this phase; the added controller and interventions are explicit research entry points only.
