# CAM C — actual recall-aligned early exit: negative control and phase-window diagnosis

## Hypothesis and contract

Phase XCIX exposed a candidate/consumption mismatch: a real DHT recall during warmup is not necessarily a positive continuation consumed by the first language distribution. Inspired by adaptive computation and early termination ([Shallow-Deep Networks, ICML 2019](https://proceedings.mlr.press/v97/kaya19a.html), [adaptive recurrent vision, NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/3a40e042c66e84659249f3254460c123-Abstract-Conference.html)), test whether stopping physical search at its first actual candidate improves accuracy/cost.

Explicit disposable research policy `retry_dwell=first_hit` (default remains `fixed`). A hit requires the intersection of live current-tick recalled IDs, authenticated eligible IDs, and a newly appended direct native search receipt in that very tick; never stale retained IDs, eligible metadata or PPR alone. Audit records actual physical tick, token index, receipt cursor range, current and intersection IDs. No changes to learning, query, native gate, owner clock, W, raw token selection or EOS. At most eight real extra presentations; no extra retries. Compare matched prefix of warm receipts and exact complete first raw run from the same trained receiver; learned and eligible admission unchanged. No answer passed to controller.

Five reconstructed 4×256/top2 native organisms; repeat seeds 1153/1181, locked fresh seeds 1201/1207/1213. Sixty held queries (30 known, 30 invalid), five independently repeated arms. Four TRAIN answer key families, held keys 4/5. Each owner acquired 24 native terminal records across 144 actual training ticks and admitted one W-only terminal-margin correction, with full actual known natural EOS terminal guard. Runtime SHA `f5f3be4781cca911160f9a5e7d9a89c20c04d234a981611ed9c845cd6ea91080`. Actual 460 free rollouts, 5,122 probe ticks, 1,638 free decoder frames, inclusive of TRAIN capture; 120 acquired records/720 training ticks distinct. All result denominators retained, no post-hoc selection.

## Results: explicitly reject naive first-hit stopping

| Arm, all 60 held queries | retries | known exact/30 | supported known exact/30 | invalid halt/30 | invalid unsupported content | recovered source | presentations | physical ticks | inspected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none/fixed | 0 | 13 | 11 | 26 | 4 | 0 | 240 | 606 | 24867 |
| learned/fixed | 12 | 17 | 14 | 26 | 4 | 4 | 336 | 772 | 27014 |
| learned/first-hit | 12 | 13 | 11 | 26 | 4 | 0 | 284 | 714 | 26706 |
| eligible/fixed | 16 | 18 | 15 | 26 | 4 | 6 | 368 | 826 | 27774 |
| eligible/first-hit | 16 | 13 | 11 | 26 | 4 | 0 | 296 | 748 | 27320 |

Learned 12/16 eligible exact actions and four misses, no false trips. Early exit saves 52/336 warm presentations and 58/772 (7.5%) total ticks, but destroys every one of four fixed-dwell positive recovered sources and three of three supported next→correct transitions. Eligible fixed recovered 6/16 sources, four supported correct; early recovered 0/16. No invalid difference because no invalid retry triggered. Fresh cohort alone (36 held trials) learned fixed 12/18 raw exact, 9/18 supported; early 11/18 raw exact, 9/18 supported. Both 16/18 invalid halt, two unsupported invalid outputs. All six fresh incomplete eligible instances were pending; neither arm recovers real evidence (raw correct unsupported outputs explicitly separated). Repeat cohort includes six searched-miss eligible instances and four pending. For fixed vs early, searched-miss hits always warm tick1, fixed actual positive source 6/6 vs early 0/6. Pending hits always warm tick5 across all ten eligible instances, actual positive consumed source 0/10 both fixed and early.

## Causal mechanism and next experiment

Native `FlatOrganismCore._prepare_language_sequence` **clears `hippo._language_recall` and resets CA3 sequence before physical query and motor preparation ticks**. Thus a direct candidate acquired in a preceding warm tick is deliberately invalidated at fresh query entry. This is a legitimate native boundary (not a bug to bypass). In the pilot, real theta clock token-index 101 candidate is in warm tick1 on searched miss; fixed8 ends 108, then query prep can retrieve at109. Pending first-stage four non-token events leaves index96, fixed8 ends104, then preparation after earlier hit101 cannot retrieve within current theta cycle. First-hit ends exactly on spent gate in both cases; raw prep clears receipt, no fresh gate for cue. The observed gate schedule and actual receipts support phase-window alignment as the next hypothesis, not preserving old recall or forcing a search/gate.

Next CI: choose additional same-query presentation duration based only on native theta clock and predicted availability of the *next actual query preparation retrieval window*, with same ≤8 ceiling; compare actual matched native fixed8, first-hit and phase-aligned. Check real post-warm direct receipts and positive mesh consumption; distinguish actual causal recovery from unsupported raw correct. Primary biological motivation: [Hasselmo et al., Neural Computation 2002](https://pubmed.ncbi.nlm.nih.gov/11936962/) and [theta-phase precession in human episodic memory, Nature Human Behaviour 2024](https://www.nature.com/articles/s41562-024-01983-9). This is only inspiration; no biological validation claim. No deferred default or forced native gate.

## Reproducibility

- [Repeat raw](cam_phase100_native_retry_dwell_repeat_2026-12-28.json.gz) SHA256 uncompressed `a6b7b7446e582060fffba91d8cccc2bdcebf1048fa3e9cbc0bf664c6724817c4`; [audit](cam_phase100_native_retry_dwell_repeat_audit_2026-12-28.json).
- [Fresh raw](cam_phase100_native_retry_dwell_fresh_2026-12-28.json.gz) SHA256 uncompressed `9a3b28c7b7a22c983e9a2b6b68111f5b51bfad6c74051495039cad5672f2b037`; [audit](cam_phase100_native_retry_dwell_fresh_audit_2026-12-28.json).
- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m tools.probes.cam_native_retry_dwell_probe --seeds 1201 1207 1213 --out /tmp/cam100.json` then independent `python -m tools.probes.cam_native_retry_dwell_audit /tmp/cam100.json --out /tmp/cam100.audit.json`.
- G3_tested=false, release_permitted=false; experimental policy only; first-hit is not recommended as a default.

Cloud CPU validation: **3455 passed, 8 skipped, 15 subtests** (474.24s); **1006 NightLab** (93.93s); final focused native controller/dwell/terminal guard **13 passed** including archive independent re-audit (floating certificate report compared within 1e-8, all physical metrics exact). Compile/diff check PASS. Research branch only.
