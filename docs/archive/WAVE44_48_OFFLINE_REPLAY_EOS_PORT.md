# Wave44–48 offline replay/EOS qualification, conditional admission only

Base: `a1666d01d7dfccb0d9ec6ebb15177b300e8a4844`. Source branch final
`ebaf5eb90756c6328ff7a7bde9678f0dadc6ba75`. Upstream Wave44 balance
`8d7f99a` / `099e2e4`, Wave45 resilience `a34c3f9` / `1e241f4`,
Wave46 homeostasis `a55ebdc`, Wave48 allocation `888ffb0`.

Admitted here as detached, **offline-only** callable helpers:
- `replay_balance.py`: scored event address and quota-respecting pure order.
- `replay_resilience.py`: event diversity admission, exact displacement
  counters, one-scan cooldown (caller owns physical transfer accounting).
- `replay_homeostasis.py`: paired zonal ATP/Ado cadence calculation.
- `replay_allocation.py`: fresh/carried quota and exact survivor indices.
- `tools/probes/eos_diagnostics.py`: terminal separation for single-segment
  direct beam receipts; checks raw decision sequence, per-row branch and
  surface token IDs, eventfulness and commit flags, stop indicators, and
  explicit token targets. A self-consistent returned ledger is not independent
  physical observation; output explicitly sets `independently_observed=False`.
  Use the existing independently bound native generation probe for that claim.

Changes vs branch: normalize numeric boundary failures (including arbitrary
size integers), check incoming epoch type even for bool/numeric equality,
clarify positional bout marker and history truncation semantics, share finite
priority validation. The original EOS helper allowed a supplied surface to
disagree with actual returned decisions and still classify it correct. This
port rejects such contradictions and missing/false terminal provenance.
Arcuate pointer-expanded and multi-segment output are deliberately outside
this narrow diagnostic; do not score them with it.

No imports/calls from Flat, Integrated, live replay qualification, config,
training, weights, checkpoints, package exports, or workflows. The modules
neither alter an existing queue nor perform a tick or a transfer. The
cadence thresholds are engineering hypotheses, not a validated physical
policy. Four new SCCO modules will change any all-source manifest even though
unreferenced; re-pin a later controlled runtime if admitted. Do not mix with
already frozen G3 receipt.

Validation: 29 tests passed, 31 subtests passed (0.30s pytest, 0.576s total,
45,988 KiB peak RSS, one CPU thread). Test includes 400 admission, 600
allocation, 512 monotonic cadence random trials and malformed receipt/clock,
quota, eventless, empty and premature EOS adversarial cases. No native run,
no GPU, no retention or performance claim. No workflow changes here;
coordinator owns focused test registration and final admission.

Scientific boundary: upstream green CI and actual queue coverage under
pressure are not learned retention. Waves47–48 lack previously correct
protected cases and had unmatched stages; Wave49/50 native tests did not
establish correct causal recall. Live balanced/resilient/homeostatic/allocated
owner hooks remain unported; activation requires independent learned
baseline, matched exposure/pressure and stages, physical transfer audits,
native free recall, retention controls, and source-pinned release evidence.
