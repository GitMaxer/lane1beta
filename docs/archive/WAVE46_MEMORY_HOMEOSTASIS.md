# Wave46 — Adaptive Memory Homeostasis

Research branch only. The existing active Flat/Lane1 cortex remains the
source of truth. This is a conservative **cadence governor**, not a new
synaptic transfer law, biological calibration or learned-memory claim.

## Native governor

`IntegrationConfig.replay_homeostasis_enabled=True` requires Wave45
resilience, Wave44 balancing and SCCO qualification. It is false/absent by
default (including legacy runtime tree and telemetry). No new timer or
learning rule is introduced. At an otherwise eligible cortical NREM replay
scan, use the actual **post-advance** paired zonal ATP and extracellular Ado:

- `release_min = min_z(ATP_z / (1 + (Ado_z / 0.35)^2))`, the existing
  SCCO engineering release proxy, not a measured biological concentration.
- `floor = chemistry.cfg.theta_energy`; if release <= floor, hold.
- `pressure = min(1, max(distinct_scored_events / capacity,
  0.5 * located_records / capacity))`. Unknown/legacy records cannot inflate
  pressure. A full single-event queue is not the same as diverse memory.
- Queue stride is 1/2/4 at pressure >= .75 / >= .25 / otherwise.
  Energy stride is 1/2/4 at normalized reserve >= .5 / >= .25 / otherwise,
  reserve = (release - floor)/(1-floor). Scan only when elapsed from BOTH
  the last actual scan and the last replay >= base interval * max(strides).
  No addressed receipts means hold. Thresholds are explicit engineering
  hypotheses, not fit to protected data.
- The governor is a veto of the existing selector: never overrides the
  existing metabolic and learning gates; never runs outside NREM, never
  accelerates beyond configured base cadence; no sleep-phase forcing.
  Hold changes neither scan/replay time, queue, event quota, retry cooldown,
  fast/slow capture factor, nor tag consumption. Normal physical evolution
  (decay, other plasticity and metabolism) still proceeds.
- Bounded counters of actual checks, reasons and latest physical decision
  are stored only when opt-in performs checks; sleep report separates
  eligibility checks from actual qualified scans and captures.
- Existing Wave45 pressure eviction/rejection is the only intentional
  discard policy: no extra forgetting/erasure of weights or hippocampal
  episodes. Limited-capacity receipts do not certify engram preservation.

Examples at base interval 40 ms, floor .2, healthy ATP=.95/Ado=0:
4 distinct scored events in capacity 4 => 40 ms; 1 in capacity 4 =>
80 ms; 1 in capacity 8 => 160 ms; low paired release <= .2 => wait,
not a forced transfer.

## Multi-cycle experimental protocol

Call `tools.probes.memory_homeostasis.run_homeostasis_experiment` only with
an isolated disposable exact anchor, pinned compiled train-only corpus
digest and ordered keys, independent protected panel digest, capacity and
hard external process limits. The five arms are no tagged cortical replay,
qualified priority, balanced, resilient, and homeostatic. All use one
matched awake-training pressure plan before sleep: exact native receipts,
ticks, trainable owner hashes and capacity. No protected target text enters
training, selection, thresholds or generation. No reserve selection.

Each arm requests NREM from awake and executes the same fixed number of
actual ticks per cycle (1–4096; 1–4 cycles, total <=16384/arm). Record actual
phase transitions, tick counts, energy extrema, queue and capture reports.
Only a requested NREM entry followed by native natural NREM→REM→awake
with measured dwell in all three phases and an awake endpoint qualifies.
A failed/unfinished cycle stops that arm; no forced wake or extra budget.
Subsequent cycles are on the evolved disposable arm (no new training).
Independent free generation on the protected panel at baseline and each
cycle is rollback-isolated. Exact token IDs and learned committed EOS are
required. Each independently correct baseline item is checked at every
completed cycle; recovery at the last cycle cannot hide earlier forgetting.

Separately, free recall of the known train prompts before pressure,
immediately after, and after each cycle documents specific trained-task
acquisition and persistence (not held-out generalization). Only an
observed incorrect→correct response counts as new acquisition; no event /
unavailable is not an incorrect response. No panel can authorize release.
Require positive native transfer in both resilient and homeostatic arms,
a real energy/cadence hold, complete local capture audit, controller
accounting and correct no-replay control; incompleteness is inconclusive.

Exact rollback after each trajectory restores the source, including native
weights, dynamic physiology/clock, RNG, queue and telemetry. There are no
candidate exports, master writes, or default flag changes. External
nontransactional hooks refused. Time limits are cooperative; use hard
external process limits per AGENTS.md.

## Validation scope

11 pure deterministic controls include 512 randomized monotonic cadence
checks and per-cycle regression/censor/audit/admission checks. Four native
CPU regressions: default config, actual zonal energy intervention and
cadence/cooldown, two complete short configured native sleep cycles on a
tiny Flat, and incomplete cycle (no forced wake); both probes check exact
rollback and matched initial training. Synthetic shortened duration and
initialized tags are test controls, not actual learned long-term memory.
The full-size trained checkpoint, normal-duration cycles, GPU, and
deployment remain unmeasured. CI runs all contract and Night Lab gates.
