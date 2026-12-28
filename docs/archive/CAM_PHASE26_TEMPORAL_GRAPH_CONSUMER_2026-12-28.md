# CAM Phase XXVI — Native PPR and retained-language temporal eligibility

**Research only.** Parent XXV f5e554020a453d3adc0489c9d105189e76cb5cb5. Phase XXV direct DHT gate prevented outdated candidate retrieval but not native PPR propagation, previous-tick recall or concept paths. This phase extends explicit one-key or multi-key scoped metadata eligibility, not a production checkpoint migration or language override.

Research: [ConTExT](https://aclanthology.org/2026.findings-emnlp.706/) motivates constraining graph exploration on both structural and temporal axes. [STRATA](https://www.microsoft.com/en-us/research/publication/strata-spatiotemporal-alignment-of-agentic-memory-for-long-horizon-preference-tracking/) (NeurIPS 2026 workshop) motivates state-specific graph traversal. [HippoRAG 2](https://proceedings.mlr.press/v267/gutierrez25a.html) inspires associative propagation, not external LLM-based recognition here; [Memory is Reconstructed, Not Retrieved](https://proceedings.mlr.press/v306/ji26d.html) (ICML 2026) motivates constraining paths rather than simply ranking retrieved facts.

## Mechanism
For one explicit fact key, Phase XXV admissible version set E. For explicit context keys, E is the union of active **known** version addresses; independent conflicts/unknowns contribute no candidates. Native DHT query still supplies actual seed candidates. Native PPR now masks explicit seeds, concept-derived episode seeds, and direct-retrieval seeds by E. Induced episode graph normalizes native weights only over live and eligible neighbors:

```
p0 = normalize(native seeds intersect E)
M_ij = W_ij / sum_{j in E} W_ij   if i,j in E
p(t+1) = (1-alpha) p0 + alpha M^T p(t)
```
Isolated nodes preserve native self-flow. Existing convergence and tie behavior unchanged. The concept graph has no per-edge temporal evidence; explicit scope suppresses unversioned concept path instead of claiming temporal proof. A returned episode path must use actual existing edges and eligible IDs, **not** a proved causal/chronological lineage. Native previous-tick language recall is checked at consumer after actual raw/retained source resolution and before native payload similarity and vote aggregation. Scoped vote values cannot exceed baseline computed on same actual input and no token created. Immutable chronology binding tuple replaces mutable metadata; scope pins both native DHT bank and graph inventory. No default change. No external graph service, target injection or new time/clock.

## Native experimental design
Three distinct tiny CPU seeds, eight actual native language versions as XXV, separate explicit known/valid times. Same earliest/last source query cues, 2 keys × 2 cues × 5 world times × 9 acquisition cutoffs × single/context modes × 3 seeds = 1080 deterministic comparisons, repeated grid states not statistically independent. For PPR compare native query-seeded retrieval, scoped direct seeds, induced native PPR and independent numerical iteration. For language consumer, **144 actual physical Life ticks** (24 per key×2×3), raw real DualHippoOut including native retained recall, 4 distinct time questions each tick; 576 paired consumer comparisons, not fake recalled IDs. Same exact observed output object/cue, no target. Additionally 12 baseline +12 scoped actual production free rollouts on known synthetic facts (112 physical eval ticks); no external target to forward, only score. Repeated actual native owner rollback verified; scope records exact bank and graph identity.

| Graph scope | Comparisons | Nonempty allowed set | Native nonempty | Scoped nonempty | Verified eligible graph paths |
|---|---:|---:|---:|---:|---:|
| Single key | 540 | 348 | 540 | 286 | 0 |
| Explicit two-key context | 540 | 420 | 540 | 349 | 32 |

All 1080 native top-5 graph results included at least one as-of ineligible candidate under corresponding metadata, but this is candidate-list disagreement, **not actual wrong answers**. 1080 scoped PPR comparisons produce no ineligible ID or path; actual scores match independently recomputed native induced graph iteration at reported precision, and all 32 returned eligible paths use actual stored PPR edges. Native concept chains nonempty in all raw comparisons, scoped none (intentionally disabled pending typed evidence). 124 missed known DHT **query combinations** in Phase XXV, not 124 unique addresses; those LSH misses remain unfilled, no hidden target injection.

528 actual consumer source receipts, 456 from actual previous-tick retained recall and 72 direct, 48 no source. Raw positive Pool C vote cases 528, scoped positive 44, actual scoped values subset/nonincreasing vs same real raw output. All 330 unknown/conflict cases with raw positive votes are blocked; no scoped votes on unknown/conflict. That is conservative gating, not proof of recovered correct answer. In actual 24 free rollouts all outputs empty and 0 exact correct; actual scoped PPR callback receipts 56 but no direct recall or language consumer receipt in those rollouts. No generation benefit / no production full language acceptance. Separate physical consumer study proved retained filtering, not end-to-end speech. Exact parent runtime independently ran 12 native PPR and 144 physical direct/retained consumer cases, all native raw outputs/detailed status identical after changes. Parent SHA verified by audit.

## Artifacts
- `cam_phase26_dht_graph_2026-12-28.json.gz`: lossless raw graph, physical consumer and free receipts.
- `cam_phase26_parent_graph_2026-12-28.json.gz`: actual exact parent control.
- `cam_phase26_dht_graph_audit_2026-12-28.json`: independent path / owner / parent audit.
- Parent reproduction probe `tools/probes/cam_native_phase26_parent.py` (run in exact Phase XXV checkout).
- Runtime source `421bab2d237e4d3833c361d36ff50a7babc89ccd45669d66b6f31da1c3880a64`; parent source `425eb82a828499769412f6990cae32c725783e73df6bb9785c658053b5b22a9b`.
- Reproduce `python -m tools.probes.cam_native_phase26 --out /tmp/phase26.json`; audit with `python -m tools.probes.cam_phase26_audit --current /tmp/phase26.json --parent /tmp/phase26parent.json --out /tmp/phase26audit.json` (decompress archived input).
- Next: actual separate DHT native temporal edge provenance rather than insertion-order causal assumptions. Typed concept evidence needed before restoring temporal concept paths. Actual LSH misses require target-blind retrieval optimization, not forced filling. G3, generalized speech and production release remain unproven.
- CPU contract suite + CAM **3251 passed, 8 skipped, 15 subtests passed** (269.59 s); NightLab/native generation seam **1007 passed** (78.20 s), overlapping groups.
- SHA256 compressed current `d9d78d75a887358c2cdef7cc77f18e17f12bbe52b2431a7df0bdb338490c04b9`.
