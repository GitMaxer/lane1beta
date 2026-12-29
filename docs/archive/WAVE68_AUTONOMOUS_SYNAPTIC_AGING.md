# Wave68 — Autonomous Synaptic Aging & Retention Clock Separation

**Status:** preregistered native diagnostic, opt-in. No production activation
or automatic policy selection. See [Wave67 native results](WAVE67_NATIVE_RESULTS.md).
Wave67 showed no fast/slow change over 512 real awake ticks, because teaching
gates also close native learned-weight decay. The testable hypothesis is that
replay transfer may become functional under different reservoir aging rates.

## Minimal mechanism

The new owner-bound `aging_scope` authorizes decay only for the existing FF
elapsed-time call in `Column._advance_synaptic_clock` during explicitly scoped,
durable non-training awake ticks. Stock semantics are identical outside the
scope; no override of inference/evaluation, training, legacy gap clocks,
recurrent or feedback synapses. All FF columns, routed or dormant, must issue
exactly one matching continuous native clock receipt per physical tick. No
additional call, clock advancement, sleep request, artificial clearing,
clamp adjustment, or checkpoint field is introduced.

The native `GenesisSynapse.advance_time` still owns the decay law and learning
permission. Native fast factor 0.9995 and each actual slow `cfg.decay` are
used per native dt. Pinned and SOFT/HARD scaffold weights are not aged. Audit
the protected-aware native arithmetic after each call, assert tag/eligibility
unchanged, record actual changes, protection and clock/phase receipts.
Presynaptic activity and resource dynamics remain native. A natural phase
change is not forced away and prevents strict awake inference; in nonawake
ticks the experimental authorization closes. Bounded cell and tick limits
prevent unbounded receipts. The audit clones FF buffers and is not intended
as a scale/performance optimization or production policy.

## Causal factorial

Hold Wave65–67 lesson schedule, teacher, native replay policy, cap L1=0.20,
and specificity accounting fixed. At cycle 6 (four known train responses,
six disjoint protected cases), take exact post-sleep state and Wave67
endpoint-certified contacts with **both** nonzero compartment shifts.
In separate exact rollback branches run:

| History | Stock clock | Autonomous FF clock |
| --- | --- | --- |
| Specificity replay, intact | 512 ticks | 512 ticks |
| Specificity replay, both compartment values reversed on common certified support | 512 ticks | 512 ticks |
| Awake-hold, intact (descriptive history control) | 512 ticks | 512 ticks |

Each is a real zero-input physical wait; the existing replay admission
interval is temporarily held at 1e9 ms in all six arms, with zero further
admissions and exact restoration. Speculative recall follows **outside** the
aging scope, so a read does not consume durable aging or teaching. Total
protocol physical ticks 3632, excluding original fixed anchor learning;
physical ceiling 8192; eval 49152, wall limit 1500 s. Primary 19/20 and
replication 29/30 independently fixed; CPU native fixture.

A paired reversal restores first witnessed fast/slow values only on common
certified nonzero support. It does not erase replay history, tags, resource
states, queue or chemistry. Report same-support native rounded sum difference,
effective weight difference, intact-minus-reversed absolute mass and hashes
at entry and exit. Pre-wait paired dose must match across aging modes. If all
four matched awake arms and nonzero support exist, report a difference of
the paired absolute L1 contrasts (aging × intact/reversed) for fast, slow,
sum and effective terms. This is a local weight-mass interaction, **not**
a general causal replay effect or a guaranteed beneficial recall margin.
Compare actual native prompt-only readout, native margins and same tick/column
drives after the hold; do not impute absent/off-prefix observations. Cross
awake/sleep history comparison is descriptive only.

Success is measured native age dose in authorized branches, no age dose in
stock, no teaching/protected mutation, no extra replay, matching schedule,
exact rollback and auditable factorial. Never require improved exact recall.
Do not infer population-level benefit from two small fixtures. Native
results, including negative findings and phase incompatibilities, must be
reviewed before any future durable aging policy.
