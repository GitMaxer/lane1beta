# Wave48 — Adaptive Memory Allocation (experimental)

## Motivating native evidence

Wave47 [CI #244](https://github.com/GitMaxer/lane1beta/actions/runs/52156957546)
was green: 2940 CPU contract tests, 1006 Night Lab tests, two native stress
measurements (8 skipped, 43 subtests). The three-seed controlled ATP reset
held 12/12 addressed receipts and attempted no captures at low ATP with
Wave46; after reset, actual aggregate L1 transfer was 182.967 (healthy
comparison 191.904). In the tiny sequential cap-two fixture, resilient
admission retained 2/2 new events in each of two blocks; homeostasis retained
2/2 in block one and 1/2 in block two with a carried receipt. Neither protected
prompt had known correct baseline recall. No conclusion about forgetting.

## Runtime decision and invariants

`IntegrationConfig.replay_allocation_enabled` defaults off and requires
Wave46 (which requires resilient/balanced/qualified replay). The existing
awake `record_credit` path stamps a new queue receipt with the chemistry
owner's actual latest wake transition timestamp, or -1 before any recorded
wake. Missing opt-in stamps are carried conservatively. A fresh event has
at least one current-epoch addressed receipt; others are carried. This
includes all residual addressed events, not just those proven energy-deferred.
A mixed event keeps a fresh representative on overflow; compare priority and
newest order within each cohort. Invalid or unaddressed receipts never enter
cohort demand. No additional event IDs or loss labels are inferred.

When distinct addressed demand exceeds capacity C and both groups exist,
reserve fresh slots proportional to demand:

    fresh_share = ceil(C * fresh_distinct / total_distinct)
    fresh_quota = clamp(fresh_share,
        max(1, C - carried_distinct), min(fresh_distinct, C - 1))

This is a chosen engineering rule, not a measured biological optimum. Old
gets the remainder. For C=1, no split is feasible: the priority selector
remains the fallback and telemetry marks the impossibility. When capacity
suffices, keep event diversity first then use duplicate/legacy remainder.
A carried receipt has no perpetual pin, and a rejected event is not held
in an unbounded side buffer. Survivor order and actual priority values
are unchanged. Selection plans indices before episodic mutation; existing
admission accounting records evictions/rejections separately. Telemetry
shows cohort demand, survivors, reservation count and infeasible count.
A cap-two queue cannot hold all three distinct events. No changes to
NREM scan eligibility, energy hold, retry cooldown, tag/weight transfer,
or hippocampal ownership. Runtime default snapshot layout is unchanged.

## Measurements

- Nine pure contracts, including 600 seeded randomized cases: exact
  capacity, event diversity, minimum cohort representation when feasible,
  accounting, deterministic indices, validation and EOS evidence.
- Six paired native reduced priority extremes (three seeds, both old-high
  and new-high): natural shortened NREM/REM/wake with matched replay-clock
  veto, exact cortical weight hash comparison, capacity two. Compare Wave46
  vs Wave48 admission only. A separate low-ATP synthetic-tag fixture
  verifies exact queue hash and zero actual attempts while held.
- Six-arm sequential native comparison, `run_allocation_experiment`
  in `tools.probes.memory_stress`: same independently pinned train families,
  protected panel, exact rollback and fixed clock as Wave47; only the
  allocated arm enables Wave48. Require actual allocation, matched native
  initial training, natural cycles, local audits and known correct recall
  before any positive retention screen. No release permission.
- Post-decode EOS diagnostics for all six arms: distinguish unavailable
  beam/no mesh/empty distribution/invalid receipt from physically committed
  empty EOS, too-short EOS and nonmatching or correct surface IDs.
  Reference answer lengths enter diagnosis **only after free decoding**,
  never the physical generator. These are descriptive receipt-local
  classifications, not causal localization to neuronal mechanisms.

GitHub Actions uploads `wave48-native-memory-allocation` JSON artifact.
Full trained checkpoint, normal-duration repeated sleep, and GPU evaluation
remain unmeasured; the reduced synthetic fixtures do not establish learned
memory improvement.
