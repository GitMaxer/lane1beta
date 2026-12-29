# Wave67 — Compartment-Coupled Replay & Effective Readout Sensitivity

**Status:** opt-in, diagnostic protocol; no release or demonstrated quality
gain until two-seed native results. Wave66's verified report motivated the
experiment: slow reversal of 606 certified contacts at cycle 6 did not
change any selected token, despite a small physical/score effect.

## Native capture accounting

The existing Wave65/66 policy and cap L1=0.20 remain unchanged. The optional
`CompartmentReplayJournal` extends the owner-bound Wave66 slow journal at the
actual qualified-capture boundary. It observes signed fast and slow deltas,
native slow transfer, fast L1, per-origin signed sums and per-contact
accumulated origin-specific deltas. It records both the mathematical residual
of the signed pair and the native rounded sum delta and effect on
`(w_slow + w_fast) * mask * u_syn * stp_gain` at capture conditions.
This is a non-actuating snapshot calculation, not a second projection.
No extra capture, learned state, policy selection or target enters the journal.
Dense tracking is limited to 262144 cells by default. Per-origin sums are
actual observed writes, not reconstructed mixed-origin counterfactuals.

## Causal paired interventions

For slow and fast, require observed between-write continuity and exact
endpoint value equality independently. A compartment with natural intervening
drift is not treated as reversible. The paired support is their intersection
with nonzero net changes in **both** compartments. Three paired interventions
use exactly that same support; two independent single-compartment arms use
their own entire certified support:

| Variant | Intervention |
|---|---|
| intact_repeat | none, full repeat match required |
| all_slow_undo | restore every eligible slow initial observed value |
| all_fast_undo | restore every eligible fast initial observed value |
| paired_slow_undo | restore slow only on the common support |
| paired_fast_undo | restore fast only on the common support |
| paired_both_undo | restore both on the common support |

Log actual slow/fast/sum/effective L1 dose and index/value hashes. Zero-dose
variants must match the intact repeat, and are explicitly null experiments,
not evidence of no contribution. All variants start from the same endpoint
and must restore the exact native export and physical tick. Mixed-origin
contacts may enter *all-write* paired reversal only if both histories are
certified, not a purported fresh-specific counterfactual. Preserved tags,
chemistry, STP state, scaffold, queue and past physiological trajectory mean
this is not a reconstruction of no-replay history.

## Actual effective FF readout

A passive external context in `compartment_probe.py` listens after the native
`w_ff.drive(..., return_transmission_gate=True)` in
`ziwago/cortex/column.py`, before spontaneous background AMPA addition.
No extra native drive, scripted activation, or scoring policy. Off by default;
no added runtime/checkpoint state. When native PDSR skips materializing its
weight buffer, the observer records unavailable effective evidence and the
actual zero output; it never borrows a stale buffer. When materialized, copy
only tracked entries from the actual borrowed buffer, use actual thresholded
input, structural contacts and sample-local input/output gate. Record active
contact-samples, nonzero terms, signed and L1 contribution and row-reduced
subset, grouped by exact origin bit pattern without double counting. Native
complete FF drive and pre-background AMPA are separately hashed and measured.
The subset sum is a diagnostic contact-local calculation from actual drive
values, not a claim that it reproduces the full GEMM, spike or decoder.

Join drive receipts by actual selected-prefix physical frame tick and column,
exclude ambiguous speculative duplicates and report missing/unassigned
receipts. Compare only common actual prefix and matching drive rows, with
separate denominators for actual drive, effective-buffer, gate and term
changes. A different effective matrix can still have no active transmission.

## Native decoder margin

Opt-in Wave49 competition receipts preserve the real eventful logits and
native ordered vocabulary (bound 4096 tokens; larger vocabulary explicitly
unavailable rather than truncated). Only after prompt-only native generation,
compute best accepted next-token score minus best other score along the
reference-compatible prefix. Record native rank, content/closure distinction,
EOS score and competing token. Reject an inconsistent native argmax and keep
missing event, unavailable vocabulary and diverged reference prefix explicit.
Compare margins on same actual prefix only. References never enter generation,
native capture selection, learning or adaptive policy.

## Predeclared delay and budget

Same multifamily fixture as Wave66: primary cortical/language seeds 19/20,
replication 29/30; 4 train cases in 2 families, 6 protected in separate
families. Acquisition 128 ticks, same 3 independent 64-tick teachers, 5
matched six-cycle eight-tick waits, equal cap 0.20 for the two paced branches:
560 ticks. The strict arm remains an observational comparator, not an
equal-realized-mass claim.

The post-specificity arm is journaled at cycles 1 and 6. After cycle 6,
two branches (residual-observe awake hold and post-specificity) each continue
for a fixed **512 native zero-input ticks**, making **1584 experiment ticks**
per seed, excluding speculative evaluation and initial fixed learned anchor.
The existing replay interval is temporarily raised to 1e9 ms in both delay
arms, then restored: no additional replay is admitted during this observation.
No forced phase, synthetic fast clearing, accelerated weight aging or
learning-rule change. Native physiology and local dynamics remain active;
the mass change is measured, not a presumed purely exponential decay. If
natural phase transitions occur, the strict matched-awake comparison is
inconclusive. If an awake late endpoint exists, perform paired localization
again, excluding any drifted contacts; otherwise retain the actual phase and
unavailable recall. No hidden extension or outcome-dependent stopping.

## Verification

Run the two independent CPU jobs in `.github/workflows/wave67.yml`.
Keep Wave60–66 kernel/observer regression checks, explicit excitatory and
inhibitory paired transfer and overlap/drift tests, cold-silent versus real
active projection, and pure margin/association tests. Require exact native
rollback, matched repeat, actual capture reconciliation, supported contact and
trace denominators, and recorded delay status. Each JSON includes raw
prompt-only answers and all paired/counterfactual diagnostics. Results apply
to the tested small fixture only. No causal retention/quality improvement or
stock integration is asserted before verification.
