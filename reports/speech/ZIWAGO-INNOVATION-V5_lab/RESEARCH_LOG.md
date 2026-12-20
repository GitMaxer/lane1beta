# V5 research log

| Work item | Scope / outcome | Resource evidence |
|---|---|---|
| Package and prior-evidence audit | V5 SHA pins and 4 selected V2 TRAIN capture identities checked; V3/V4 rescored without replaying old model jobs; corrected the V4 “0 ticks” statement in `output/V4_ERRATUM.md`. | `output/v5_prior_review.json`, `output/input_manifest.json` |
| Supplied V5 tests | 6/6 passed. | 0.57 GB peak, 35% RAM / 30% CPU caps. |
| V5 screen + frozen-W controls | Exact V4 baseline identity, event/comparator summary, fixed-W ablations. `fixed_original_cv_mismatches=0`; candidate gate did not pass. | 0.81 GB peak, 55% RAM / 50% CPU caps. |
| Deep readout and information-loss diagnostics | 4 seeds × 9 representations; 7,776 within-family permutation fits; full six-class margin diagnostics; leave-family-out position probe. Archived CV parity: 144 matches, 0 mismatches, plus 32 rows without a full seed baseline due to one unsupported fold. | 1.07 GB peak, 55% RAM / 50% CPU caps; 0.4 min. |
| Individual-excitability operator math | 96 real archived zone traces; formula, bounds, direction controls, decay, expiration, and threshold-delta contract passed. No live neuron-step integration. | 0.55 GB peak, 35% RAM / 30% CPU caps; 0.1 min. |
| Model / generation | Not run. The V5 candidate gate failed, the archived comparator lacks necessary per-cell pre-latch state, and V5 provides no separate authorized model session. | 0 model jobs; no checkpoint loaded. |

Two offline harness issues found during analysis were corrected: the shared V4 `LightJob` intentionally drops `presented_input`, so the deep diagnostic now reads only that field from the raw position-0 record; and the seed-20264003 CV check now distinguishes a missing full-CV baseline from a prediction mismatch. The final result is `PARTIAL_CV_BASELINE`, not a scientific failure. Prior failed attempts remain in the lab output directory for audit; the evidence ZIP includes the successful logs and this summary.
