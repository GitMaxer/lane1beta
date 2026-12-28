# CAM CI — reserve the native theta retrieval window for query preparation

## Mechanism and mathematical model

C identified why stopping on the first actual DHT hit fails: native query preparation legitimately clears the prior language recall and resets the CA3 sequence. Warmup can spend the only retrieval window in that cycle, leaving the actual prompt and motor preparation unable to acquire a current source. Instead of keeping stale recall, forcing a gate, or changing the decoder, align **when** actual query preparation begins. Motivated by theta-phase encoding/retrieval models ([Hasselmo et al., Neural Computation 2002](https://pubmed.ncbi.nlm.nih.gov/11936962/)), human episodic phase precession ([Nature Human Behaviour 2024](https://www.nature.com/articles/s41562-024-01983-9)), and hippocampal-neocortical task-stage coordination ([Nature Communications 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10739909/)). Mechanistic analogy, not validation of biology.

For the exact read-only token-domain clock state after each real warm event, with token index (i), cycle length (C), previous theta sign (s), and retrieval-spent flag (b), compute
```text
θ′ = sin(2π · ((i+1) mod C) / C)
b′ = b AND NOT(θ′ > 0 AND s ≤ 0)
g′ = (θ′ ≤ 0) AND NOT b′
```Use the native implementation's floating arithmetic order, not an integer-cycle assumption. Stop after the first actual warm event (minimum1, maximum8) whose **next** actual token event is predicted retrieval-ready. This predicts scheduling, not source presence, score or correctness. No synthetic ticks, gate mutation, clock fast-forward, carry-over memory or output filtering. Unsupported non-token clock has no prediction and consumes fixed cap. The default remains fixed; explicit experimental `phase_aligned`. Report native clock fields, prediction, actual receipt cursor, actual **post-warm/pre-cue** direct calls and positive consumed source. Query prep still takes its native real steps and clears the old receipt. Every stage restores the exact owner; no W writes from controller. Seven independent matched policy arms: none-fixed, learned/eligible × fixed/first-hit/phase-aligned. Actual stage one raw action, scope, physical gate admission unchanged.

## Native results

Exact runtime SHA `75e255d17f0c02a18fd41aa100414ba9c3bcd1f446c71016bb41eb0e023b5916`. Five physical 4×256/top2 reconstructed native owners, repeat seeds 1153/1181 and fresh locked 1223/1229/1231. Same six fact keys, 24 actual terminal stores/144 native acquisition ticks per owner, TRAIN keys0–3, held keys4/5. Every owner admitted the same all-known natural terminal guard (R2,m.15,α.5,drift1.5,8192 max iterations) with one exact W-only correction. Actual 616 free rollouts, 6,723 probe ticks, 2,254 free decoder frames including TRAIN capture and all independent arms, plus 120 terminal acquisitions/720 native acquisition ticks. Per arm 60 held queries, 30 known (including pending) and 30 invalid. No expected output enters the controller; independent evaluator scores observed raw selection and source support.

| Arm | Retries | Known exact/30 | Supported exact/30 | Invalid halt/30 | Invalid unsupported | Source recovery | Correct recovery | Physical ticks | Direct calls / inspected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none/fixed | 0 | 10 | 10 | 28 | 2 | 0 | 0 | 606 | 392 /24310 |
| learned/fixed | 14 | 14 | 13 | 28 | 2 | 4 | 3 | 794 | 424 /26720 |
| learned/first-hit | 14 | 11 | 10 | 28 | 2 | 0 | 0 | 732 | 420 /26412 |
| learned/phase-aligned | 14 | 23 | 23 | 28 | 2 | 14 | 13 | 764 | 414 /25979 |
| eligible/fixed | 17 | 15 | 14 | 28 | 2 | 7 | 4 | 834 | 433 /27417 |
| eligible/first-hit | 17 | 11 | 10 | 28 | 2 | 0 | 0 | 747 | 426 /26880 |
| eligible/phase-aligned | 17 | 24 | 24 | 28 | 2 | 17 | 14 | 804 | 423 /26676 |

**Matched mechanism:** learned 14/17 eligible exact raw action+EOS, 3/17 misses, no false trip. All 14/14 phase-aligned retries acquired an actual post-warm direct receipt and positive consumed source, versus fixed4/14 and first-hit0/14. For searched misses, timing selects warm8, reproducing fixed native stage. For pending, timing selects warm4 instead of fixed8 or naive first-hit5, enabling native prep's next real gate and positive continuation in 10/10 learned pending cases, correct+EOS10/10 vs fixed0/10 supported. This difference is physical, not a gate override. Overall supported known exact13→23/30 and learned next→supported correct3→13/14; repeat-next4→0. Physical ticks794→764 (−3.78%), warm presentations352→312 (−11.36%), direct calls424→414 and inspected26720→25979. Raw invalid halt28/30 and two unsupported invalid outputs unchanged (no invalid retries).

### Locked fresh cohort only

- learned/fixed: known exact9/18, supported8/18, actual positive recovery0/6, invalid halt18/18, physical438.
- learned/phase-aligned: known exact and supported14/18, **6/6 learned pending retries yield actual positive source and correct+EOS**, invalid halt18/18, no unsupported raw known or invalid content, physical420; one of seven eligible missed action, that missed searched-miss was admitted by eligible control but recovered a source without a correct completed answer.
- eligible/phase-aligned: all7/7 actual positive recovery, correct6/7; known supported14/18, invalid18/18 halt. No production guarantee: denominators small, wrong known content in three fresh outputs, one known empty in 1229, two unsupported invalid parametric outputs in repeat cohort, actual clock domain only token geometry under test.

Next CII: acquire native strict-search actual TRAIN incomplete examples and preserve original nonretry fit and all natural EOS terminal witnesses at equal or lower row budget. Compare exact original W0 correction to stage-aligned action credit; no held-key labels. Improve missing learned next while preserving supported answer, invalid halt, and bounded cost. Full-vocabulary scaler separately remains detached; no default/deployment change.

## Evidence

- [Repeat raw](cam_phase101_native_retry_phase_repeat_2026-12-28.json.gz) SHA256 uncompressed `9282b1fa36facc273d42485f1204bd2e06b57ca60a74063418b3032f074cb02f`; [audit](cam_phase101_native_retry_phase_repeat_audit_2026-12-28.json).
- [Fresh raw](cam_phase101_native_retry_phase_fresh_2026-12-28.json.gz) SHA256 uncompressed `8046449a086640db0a9e63277fd63219574bbe683e97b45ca6b3eae6981c5c1e`; [audit](cam_phase101_native_retry_phase_fresh_audit_2026-12-28.json).
- Reproduce: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tools.probes.cam_native_retry_phase_probe --seeds 1223 1229 1231 --out /tmp/ci.json`; `python -m tools.probes.cam_native_retry_phase_audit /tmp/ci.json --out /tmp/ci-audit.json`.
- G3_tested=false; release_permitted=false.

Cloud CPU validation: **3463 passed, 8 skipped, 15 subtests** (490.78s); **1006 NightLab** (100.05s); final focused native controller/dwell/phase/terminal guard **21 passed** including archive independent re-audit. Compile/diff check PASS. Research branch only; remote CI checked separately.
