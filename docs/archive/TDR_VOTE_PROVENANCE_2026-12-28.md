# Optional TDR and DHT vote ancestry receipts

Base `1a315fda486a8a5828c61570eee869ab42735065`; candidate runtime
source SHA256 `a4512ed13a33266ebb54291ea3273950acee873b83c427d6b479e94f32c396db`. Selective port of PR19 Phase 6
`d4305c9`, not a whole-branch merge or active new routing policy.
No new runtime owner attributes, no generation flag, no automatic capture.
Default reports and token/weight/clock behavior are unchanged.

- `TokenCandidateIndex.propose(...,capture_pool_provenance=True)` adds
  `pool_c_rank_contributions` for selected finite positive context support,
  using the same actual capped rank gain as the proposal. Dropped, reserved
  or forced-without-support tokens never receive a fabricated contribution;
  zero gain/empty/no-signal returns an explicit empty map. If old
  int-convertible score-key aliases exist, each actual rank contribution is
  summed in its original order, not silently overwritten. This is shortlist
  support, not a decoder score contribution.
- `DualHippocampus.language_evidence(...,return_diagnostics=True,
  capture_vote_ancestry=True)` adds `vote_owner_episode_ids` (every
  positive contributing native DHT episode ID) and
  `vote_winning_episode_ids` (only IDs tied for the actual maximum
  continuation vote). Distinguish supporting from effective-max episodes,
  including repeated tokens, nonpositional IDs, prefix recovery, old valid
  recall and stale/contested/malformed owners. Existing token authorization,
  maximum vote and native DHT owner-address checks are not weakened. Capture
  arguments must be exact booleans, and ancestry requires explicit diagnostics.

## Evidence

One-thread CPU gate: **80 passed** (new targeted test file plus existing TDR,
Wave35/37 memory and Night Lab prefix identity suites). No new skips.
An old deliberately excluded test
`test_language_wiring_credit.py::test_stored_episode_with_nonpositional_id_votes_in_real_decoder`
fails identically on the unchanged base because it clears recalled IDs
while leaving stale scores, correctly producing invalid_recall_receipt.
The fixture is not weakened or fixed in this focused port.

Independent baseline/candidate default parity:
`tools/probes/tdr_vote_provenance_parity.py`, public GPT-2 assets,
3 seeds × (8 TDR cases + 5 actual DHT receipt cases) = 39 complete
data-only raw reports, 39/39 exact including 15 owner-byte receipts, SHA256
`ff853c02428d0680e35dfadeebfbbae9fc7658d8d1e813f037cec566dc691f34`.
Six native default generation cases (3 seeds × eventful/eventless), complete
raw result and initial/restored owner SHA exact on both checkouts,
SHA256 `c08ceb88681704e54390f067b0e8bfc3ae512a855053935d02f8c7c1b892f73f`.
No GPU speed, memory-learning, language or new G3 results claimed.
