# V6 physiological-state axis: scope and implementation boundary

## Current registered comparison

This V6 job plan fixes `state_ticks=0`:

- `Ziwago_V6/START_HERE.md` defines native N as `state0`.
- `Ziwago_V6/ENGINEERING.md` requires exactly two preparation ticks and explicitly requires `state_ticks == 0` for a 19-tick comparator/replay window.
- `runner_v6/run_v6.py` constructs `Route(..., state_ticks=0)` unconditionally.
- `runner_v6/launch_v6.py` has no state-tick or seed-axis argument.

The V2 lab helper `state_vi2.condition_state()` accepts 0, 4, or 12 zero-input ticks, but its existence does not make those conditions part of the current V6 registered launcher. The V6 results from this plan therefore cannot establish whether a different physiological state causes better or worse speech. A blocked runtime is also not a negative state result.

## If the architect later authorizes a separate state experiment

Do not silently edit the current A/A→M→H/P plan. Register a separate exploratory state protocol and version its source/data hashes. The comparison must preserve the same initialized structural weights and SLL E/T/W, fork the same post-preparation dynamic state and RNG per condition, apply the declared 0/4/12 zero-input ticks only inside `evaluation_context`, record state drift, and compare target-free output with the full vocabulary. Keep state-maintenance ticks outside the P first-response Episode: the current V6 `Episode.count` maps the two prep ticks directly to `k=-2,-1` and the next tick to response `k=0`. A nonzero state interval inserted while the Episode is active would mislabel those ticks and consume its 19-tick capture window. Verify/correct that boundary before any new state job.

No state-axis code or live-organism behavior was changed in this iteration. This document records the experiment boundary and a specific harness hazard for any future extension.

## Minimal follow-up protocol (design only; not part of V6)

The smallest interpretable state test can use the existing `state_vi2.condition_state()` intervention, but it requires a separately versioned protocol and route. `Route.run()` currently creates `Episode` before `prepare_query`; because state ticks use the same hooked `life.tick`, adding 4 or 12 ticks there would consume comparator indices and corrupt the M/P window. Do not reuse that observer around the state intervention.

Suggested branch order for a future approval:

1. Fit one SLL projector on the already-declared TRAIN split, then freeze and hash the same E/T/W/Z/R and topology for every state arm. Never fit a state-specific head.
2. For each fixed seed and prompt, enter `evaluation_context()` from the identical pre-query baseline, run the same native `prepare_query` once, and retain its resulting query vector. The actual flat evaluation context snapshots runtime state and restores it in `finally`; this is the existing branch-reset contract to verify in that future harness.
3. Apply exactly 0, 4, or 12 zero-input ticks with `concepts=[]`, no hippocampal learning and identical branch-initial RNG. Reseed the post-intervention stochastic stream identically before generation so RNG advancement from the different tick counts does not masquerade as state effect. Record both pre- and post-intervention dynamic-state fingerprints; reject any learned-weight/topology drift.
4. Do not instantiate the V6 comparator `Episode` in this test. Capture native physical frames and real zone rasters through a separate nonintervening observer. This keeps state-maintenance ticks out of the first-response onset labels and avoids applying the P threshold experiment.
5. Run target-free full-vocabulary generation with the same single trained SLL head and prompts in each arm. Score outputs externally against the hash-bound evaluation labels; report silence, raw IDs, first subject/action, joint exact response and EOS separately. Pair by seed and prompt; do not select state duration from confirmation data.
6. Require deterministic replay of each branch, exact weight/topology identity, transaction rollback after success and injected exception, and matching resource protections before interpreting any state contrast.

This proposal makes a state effect distinguishable from differences in weights, lexical input, tick indexing, RNG consumption, or the comparator intervention. It does not claim that V6 has measured such an effect, and it introduces no new state duration into the active V6 protocol.


## Final V6 state-axis status — 2026-12-11 11:40 UTC

All V6-009..017 job specs retained `state_ticks=0`; no physiological-state intervention occurred. Three different model seeds do not identify a causal state effect because synaptic/initialized matrices and RNG topology vary by seed. V6 therefore leaves state-dependent readiness untested; a separate same-weights, same-prompt, same-RNG experiment with Episode boundaries after neutral ticks remains necessary.
