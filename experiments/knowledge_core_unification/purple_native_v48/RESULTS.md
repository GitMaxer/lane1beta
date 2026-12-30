# P48 — native first-loss and content/closure decomposition (V17f archive)
**Status:** read-only archive reanalysis, not a fresh native owner, not a treatment or causal isolation. No runtime/default changes and no release. Source: [Blue V17f exact pin](https://github.com/GitMaxer/lane1beta/blob/50f7642b8ca8b684d7ec0fff5fd993620686b342/experiments/knowledge_core_unification/blue_hmce_engineering/V17F_READ_PHASE_LOCALIZATION_RU.md). P47 changed native read/score geometry without changing decisions; here we locate which observed seams are already unstable and split content competition from EOS availability.

We independently read 6,873 complete JSONL receipts, checked decompressed SHA256 685f9089409339fc0450bad766438380dd8ae7940dd399c349852065c314fde0 and terminal original restore. 144 target-free records joined across the same exact source keys (24 A and 48 B pairs), full 50,257 float32 vocabulary score hashes and winners, actual first emitted decisions, actual 516D committed feature hashes, selected q and source receipts, 576 native teacher records. Expected tokens were used only post hoc; no target-output authority or teacher-forced free query is admitted.

| Changed pre→post | Old A (24) | New B (48) |
|---|---:|---:|
| Source base/delivered | 0 / 0 | 24 / 24 |
| Actual selected row/post-cleanup q | 0 / 0 | 24 / 10 |
| First relative nonprep tick input/route set/mesh/spikes/final | 24 each | 48 each |
| First committed read / full scores | 24 / 24 | 48 / 48 |
| Number of first nonprep physical frames | 24 | 39 |

This identifies differences **already at the first logged nonprep physical input** despite exact old A source and q; it is not proof of the earliest causal divergence (prep physical histories and recurrent owners differ). Stable upstream geometry is insufficient. Neither the route/input change nor W alone is isolated.

## Newly separated failure modes

| Post-B observed free decision | Old A (prior all 24 exact) | New B (prior 48 wrong closed) |
|---|---:|---:|
| Native exact content+learned EOS | 3 | 1 |
| First correct content, actual next eventless at correct prefix | 6 | 13 |
| First eventful premature EOS | 10 | 17 |
| Wrong content, learned EOS | 4 | 17 |
| Wrong content, no learned EOS | 1 | 0 |

All terminal first reads are eventful. **19/23 first-correct cases fail because STOP is physically absent at the correct prefix**, rather than a wrong content first decision. All 19 have rank position 1, exact correct observed prefix, eventful=false and finish reason no_mesh_event. Do not equate this with wrong-token EOS or force more output. Only 3 old cases have matched pre/post eventful read at the same correct prefix; all kept exact and their EOS margin increased (median +2.1073), not evidence across the 21 failures. 15 old/34 new after-B queries never observe the correct content prefix; STOP at that prefix is unassessed.

For each query, use actual full vocabulary scores and define M_C = target minus strongest non-EOS non-target rival; M_E = target minus EOS; M_EC = EOS minus that strongest content rival. Identity M_E=M_C−M_EC holds per frame. The rival may change across time (adaptive strongest-rival contrast).

| Post minus pre median | Old A | New B |
|---|---:|---:|
| M_C | −1.2373 (24/24 lower) | +13.2599 (48/48 higher) |
| M_E | −3.4248 (24/24 lower) | +11.1697 (48/48 higher) |
| M_EC | +2.1887 (24/24 higher) | +2.0656 (48/48 higher) |

Old A degradation includes competitive content weakening AND relative EOS strengthening. New B content vs rival improves substantially but EOS also strengthens relative to rival; no uniform EOS-only explanation. All 13 new correct first content but silent STOP episodes and 6 old such episodes are actual events observed on the correct prefix, not counterfactual. Native B teacher ONSET 68/96 scored, STOP 31/96 scored; availability not accuracy.

## Next controlled engineering gate

1. Reuse an independently genuinely acquired frozen A owner and exact current source/CA3; collect actual source→mixed input→route/mesh/spikes→final→committed read→full scores on ordinary first and correct observed STOP prefix. If absence at STOP, qualify separate actual recovery window with identical cue and tick budget. Require no changes on already eventful ordinary positions; absence remains unavailable.
2. First isolate physical route/read with owner/W frozen, comparing lawful observed route/phase intervention vs matched sham, target-free. Then independently compare local W credit direction with frozen paired physiology/teacher receipts, not an arbitrary score intervention; exact replay and rollback. 
3. After qualification compare a factorial treatment on an untouched independent acquired cohort. Require old exact content+EOS retention and genuine new held role/content/EOS; no compensating old loss with new gain. Prioritize conditional phase relearning of actual STOP availability and content competition; do not blindly increase D, clamp EOS, or substitute target/known-answer routes. Report old/held pairs, wrong content closure and unobserved vs unavailable STOP separately.

Limits: single donor owner 3719, same cohort as V17f, observational only. A/B cells and paired queries aren't independent experiments. Route/input/read/W co-evolve. The full runtime was not executed: native backend absent in current environment. No causal mechanism or speedup claimed. Ten independent unit tests (including wrong prefix, forged exact, finish and selection mismatches), exact archive rerun below.
