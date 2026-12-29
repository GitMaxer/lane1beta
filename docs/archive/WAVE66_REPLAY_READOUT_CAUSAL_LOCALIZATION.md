# Wave66 — Replay–Readout Coupling & Causal Retention Localization

**Status:** experimental, predeclared protocol; not a release or a claim of learning improvement.

## Motivation

Wave65 constrained support writes after post-only priority selection and verified
actual replay transfer. More slow-weight transfer need not improve free recall:
a different cortical input, event, decoder feature, raw score, selected token or
closure is a distinct observed boundary. Measure that coupling before changing
the learning rule or increasing the replay budget.

## Fixed physical experiment

Reuse the Wave65 multifamily native fixture, primary cortical/language seeds
19/20 and replication 29/30, with four training prompts (two families) and six
protected prompts in disjoint families. Two acquisition epochs (128 ticks), a
sealed episodic residual bank, three independent 64-tick teacher branches and
five independent six-cycle, eight-tick waits: 560 physical experiment ticks.
Three awake holds, two natural sleep branches on the same trained anchor:
`paced_post_capacity` and `paced_post_specificity`, both cap 0.20. The previous
Wave65 policy, actual support<=post/3 and adaptive lead remain unchanged.
The strict branch is an observational comparator, **not** an equal-realized-mass
comparison. No new teacher or automatic tuning. This experiment is diagnostic.

## Native journal, no invented replay

`ziwago/scco/replay_write_journal.py` is opt-in and owner-bound through the
existing FreshReplay qualified capture function. It records actual slow-weight
before/after values and a union of origin bits, not forecast or intended writes.
For every column call the moved-contact count and L1 reconcile with the actual
audited capture. Changed-index and endpoint-value hashes, capture tick,
presentation identity and origin counts are retained in the report. Dense
storage is bounded (262144 dense cells by default). No new state in a checkpoint.

A contact is eligible for reversible slow-only intervention when it was
actually changed, each observed later capture started at the previous recorded
endpoint, the current slow value exactly equals the last recorded endpoint,
and the net delta from the first observed before-value is nonzero. Record
discontinuities, mismatched endpoints, exact zero nets and eligible contact count
and net L1 separately from cumulative native transfer. A contact touched by
multiple cohorts is excluded from the exclusive fresh-post intervention.
Endpoint equality does not prove that there was no unobserved intermediate drift.

## Endpoint diagnostic

At the natural awake endpoints of cycles 1 and 6 in the post-specificity arm,
`tools/probes/replay_readout.py` invokes the same native prompt-only free
generation in a separate rollback transaction for each variant:

| Variant | Only intervention |
|---|---|
| intact_repeat | none; exact matched-repeat control |
| all_replay_slow_undo | restore eligible replay-touched slow contacts to their first observed values |
| exclusive_fresh_post_undo | same but only exclusively fresh-post contacts |
| hippocampal_token_cues_off | existing Wave49 episodic token-evidence and apical-feedback flags off |
| fresh_post_undo_and_cues_off | combine the preceding two |

Each variant starts with the same exported native state and physical tick;
within it only the specified intervention applies. Freeze no fictional
trajectory. Undoing slow replay writes does **not** recreate a sleep history
without replay: fast compartment, tags, physiological state, scaffold and
queue remain at endpoint values. Cue-off disables those two existing token
actuators, not all hippocampal processing. The endpoint and each variant must
restore the exact native export; null slow intervention must match the repeat.
The endpoint report is inconclusive if the unmodified repeat is not matched.
No evaluation result affects a physical branch or selects the next replay.

## Readout localization

`ziwago/organism/readout_coupling.py` records the actual selected token
position and prefix, context and hippocampal preparation receipts, presented
mesh input fingerprint, physical event frames, decoder features/event,
raw score fingerprint (only if an event was available), argmax, and committed
decision. Align only common **actual** selected prefixes. Count comparable,
different and unavailable evidence separately, retain divergent-prefix counts
and each case, and compare the combined arm against both single arms.
An observed earlier changed boundary is not proof of downstream mediation.
Reference options only enter observer classification *after* free generation:
localize the first failed reference-prefix decision, distinguishing absent
events, missing evidence, wrong content, premature EOS, search divergence and
uncommitted closure. Exact completion status is retained independently.

## Verification and interpretation

Run `.github/workflows/wave66.yml` on the research branch with independent
primary and replication jobs. Kernel contracts include actual excitatory and
inhibitory contact capture, provenance overlap, endpoint drift, discontinuities,
dense budget and reversal, prior Wave60–65 replay contracts, plus six pure
observer tests. Native reports retain full panels, exact rollback receipts,
reconciled transfer, physical cycle budgets, and common-prefix comparison
denominators; use artifact JSON, not synthetic recall metrics. No quality
improvement, causal slow-weight contribution or protected-family transfer is
claimed before native results. Two fixtures are not generalization evidence.
