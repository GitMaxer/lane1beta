# Wave45 — Memory Resilience (Flat / Lane1)

27.12.2026 — research branch, opt-in. Wave44 CI #207: 2904 CPU contract,
1006 Night Lab native, 8 skipped, 43 subtests; 6852 collected. All steps
successful. Master checkpoint and main are not touched.

## Why this follows Wave44

Wave44 balances *surviving* addressed episodes during NREM. The previous
awake FIFO admission can evict an entire rare event when a long event
contributes many token receipts. A second gap: a valid positive preview
can become a zero actual capture on the subsequent physical tick; repeated
high-priority retries can then delay alternatives.

Wave45 introduces two bounded, opt-in changes in the real Flat driver:

`IntegrationConfig(replay_qualification_enabled=True,
replay_balanced_enabled=True, replay_resilience_enabled=True,
replay_audit_enabled=True)`.

### Event-diverse admission

- `record_credit` constructs exactly the native scored receipt and captured
  physical afferents as before. No invented event ID, loss, priority or tag.
  `plan_admission` is read-only before admission/hippocampal storage; only
  after native evidence succeeds does the queue receive its survivor list.
- No change below capacity. On overflow, rank each addressed event's
  records by original priority, newest on exact ties. Select one per event
  before offering second slots, then third, and so on. If unique events
  exceed capacity, the highest-priority representatives win, so some
  events are still lost. Preserve relative order of selected records.
- Legacy/malformed locator records fill remaining capacity FIFO, newest
  retained; do not infer missing IDs. They may be evicted preferentially
  during pressure. Incoming records can be rejected without evicting any
  existing record. Existing replay eviction count tracks actual old-record
  removals; a rejected incoming item does not increment meta applied credit.
- Bounded scalar telemetry counts attempted, admitted, rejected, existing
  evictions, legacy evictions, lost previously represented events, and
  last pool coverage. It is not a language-quality or synaptic provenance
  metric. O(N log N) metadata selection on overflow, no dense weight copy.

### Retry cooldown

After a **zero actual** qualified capture, reinsert the same record as
Wave44 and defer its event (all associated queued rows) for precisely
one subsequent eligible native scan. The cooldown is consumed on a scan,
not a tick blocked by metabolic/learning/interval gates; no candidate
ready means the scan may be empty. This prevents consecutive selection
of the same failing event but does not guarantee eventual service under
arbitrary physiology or priorities. No quota consumption on no-op. On
the next eligible scan it can compete again. Reset at a new actual NREM
bout. State is runtime-owned/snapshot-bound. The native qualification,
mutable masks and fast-to-slow transfer are unchanged.

Default flag absent in legacy/default runtime trees, false. Wave44's
selection remains unchanged when Wave45 is off.

## Four-arm pressure and retention experiment

`tools/probes/memory_resilience.py::run_resilience_experiment` extends
Wave44's actual native disposable trajectory with a fourth candidate:
no cortical tagged replay, qualified priority, Wave44 balanced, Wave45
resilient. All start at the same exact anchor and RNG.

- Caller explicitly pins a compiled corpus digest and ordered train keys;
  verify record digest, connected split disjointness and only unambiguous
  train records. No development/reserve outcomes. Native tokenizer and
  exact prompt/answer encodings must agree; panel cannot share exact native
  prompts or declared families with the train exposures. Semantic panel
  independence is still operator responsibility.
- All arms receive the SAME controlled capacity and SAME awake native
  spiking + hippocampal training (`train_wave_with_neuromodulator_reward`).
  Real loss/event receipts only; record eventless/blocked outcomes.
  If training leaves awake or triggers replay, refuse matched protocol.
  Compare exact ordered receipts, physical training ticks and the actual
  trainable cortex/Mesh/decoder owner hashes across branches, not just
  averaged loss. These hashes are not all physiological/hippocampal state.
  Queue diversity, scored-event coverage, evictions and rejections are
  separately reported. Unmatched training, no scored credit or no observed
  overflow is inconclusive; never claim an improvement from empty queues.
- Same fixed sleep budget, native phase transition, actual transfer audit.
  Independent baseline and post-sleep free recall using Wave44's pinned
  protected panel with committed EOS, no rehearsal or teacher input.
  Loss of any baseline-correct case blocks favorable candidate retention;
  missing observations/no natural wake/no positive capture cannot pass.
- Exact transaction rollback after every arm, including failures.
  No external callbacks, deployment, candidate installation or release.
  No global G3 inference. Capacity defaults 8 (max 128), 16 train pairs and
  128 scored positions max by default, 4096 training ticks, 4096 sleep
  ticks, 1200-second cooperative deadline. Use limited runner and fresh
  disposable anchor for a real full-size experiment. Physical/time limits
  are checked between native calls, not external deadlines.

## Validation

Local 41/41 pure Wave41–45 tests (9 new); one randomized test checks
400 streams/queue configurations. Example controlled flood: FIFO preserves
1 distinct event of 3; Wave45 preserves 3 of 3 at identical capacity.
This is receipt coverage, not learned recall.

Four native CI tests: flag contract, actual reduced Flat queue overflow
with matched awake weight tensors, actual zero-capture retry under an
explicitly injected factor-zero fixture, four-arm tiny native train/sleep
probe and exact rollback. Tiny short sleep intentionally cannot prove
learned retention. Initial CI #209: 2916 passed, 1 failed, 8 skipped, 43 subtests. The
tiny fixture's decoder had IDs absent from its synthetic loaded vocabulary;
the real native trainer correctly refused them. Completed the fixture
inventory before anchoring and added native vocabulary preflight in the
probe (no bypass of native validation). Corrected CI pending. No full-size checkpoint,
GPU or deployment.
