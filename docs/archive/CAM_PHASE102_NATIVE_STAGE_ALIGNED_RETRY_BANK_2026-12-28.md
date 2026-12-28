# CAM CII — native-stage-aligned action credit: measured replacement tradeoff

## Hypothesis and contract

Phase CI made physically aligned retrieval reliable once an action is admitted, yet the learned next+EOS action missed some actual eligible incomplete states. Test whether fitting actual strict native first-stage incomplete observations instead of expanded-world hold/miss examples improves transfer. Inspired by group-robust generalization ([Sagawa et al., ICLR 2020](https://arxiv.org/abs/1911.08731)), training retrieval with actual candidate distributions ([Learning To Retrieve, CIKM 2020](https://arxiv.org/abs/2010.10469)), and risks of static hard example selection ([Optimizing Dense Retrieval Model Training with Hard Negatives](https://arxiv.org/abs/2104.08051)). Selection here is deterministic physical strata, not those external training algorithms.

Five reconstructed native owners, exact unchanged source SHA `75e255d17f0c02a18fd41aa100414ba9c3bcd1f446c71016bb41eb0e023b5916` from CI. Repeat1153/1181 and locked fresh1237/1249/1259. Original bank reacquired identically. Separate strict TRAIN only native bucket captures: A, B and known pending for each of four TRAIN keys (12 per seed), four actual warm ticks, same recovery window cap1 as actual controller. A retry teacher row may be collected only if real eligible known scope, actual pending/strict direct-searched miss, no positive consumed source, same query and exact first feature digest as prior raw observation. Actual conditional next-prefix terminal, both rows eventful. No labeling known lack of retrieval as halt, no expected held answer, no stale/synthetic credit. For base budget B equal to existing retry row pairs, choose actual strict miss and pending approximately balanced, rotating distinct keys independently within each state, deduplicate identical first+terminal feature pairs, prefer actual strict samples. Preserve every original nonretry fit constraint and same original known natural EOS-terminal guards, never increase fit rows (32). W0 restored exactly across banks; one bounded W-only correction per admitted bank. Same read-only phase-aligned physical controller evaluates none/learned/eligible independently; identical first-stage warm receipts and initial availability cue across W-only arms.

All 10/10 native local banks admitted and wrote one W correction on frozen-feature certificate; all 23 selected retry groups were actual strict native rows (12 searched-miss, 11 pending). 5 owners,120 actual acquired terminal records,720 actual acquisition ticks; **618 actual free rollouts, 6778 physical probe ticks, 2138 free decoder frames** including unique TRAIN captures (reused fit rows counted once) and independently repeated held arms. No held data in selection.

## Results: no promotion of replacement bank

| Same matched 60 held queries per arm (30 known /30 invalid) | Retry count | Known exact | Supported known exact | Invalid halt | Known unsupported | Recovered sources | Correct recovery | Missed eligible | Physical ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original / none | 0 | 8 | 8 | 28 | 0 | 0 | 0 | 2 | 612 |
| original / learned | 14 | 19 | 19 | 28 | 0 | 14 | 11 | 2 | 766 |
| original / eligible | 16 | 20 | 20 | 28 | 0 | 16 | 12 | 2 | 792 |
| aligned / none | 0 | 10 | 8 | 28 | 3 | 0 | 0 | 4 | 614 |
| aligned / learned | 12 | 19 | 17 | 28 | 3 | 12 | 9 | 4 | 756 |
| aligned / eligible | 16 | 19 | 19 | 28 | 0 | 16 | 11 | 4 | 794 |

No false trip, no repeat-next in either action policy; two unsupported invalid outputs in repeat cohort unchanged. Replacing retry constraints improves repeat seed1181 from 4/6 to 6/6 eligible action admissions (supported exact3→4/6), but degrades repeat1153 from 4/4 to 2/4 (supported exact6→3/6). On the fresh cohort original learned admitted6/6 eligible and aligned4/6; both supported10/18 and invalid halt18/18. Aligned raw exact11 vs original10 is not a real improvement: one unsupported known content. All 16 actual second sources are recovered in eligible control both banks, but even correct source does not guarantee output. Overall learned supported19→17, misses2→4, unsupported known0→3. Saving 10/766 physical ticks is a misleading apparent benefit caused partly by missed actions, not successful efficiency. Reject replacement as a default. Retain the original bank and explicit phase-aligned experimental controller.

Key inference: balancing by state independently permits concentrating credit on fewer key families (e.g. admissible strict miss and pending on the same keys), while expanding the observed action classes can move the same W bottleneck away from correct content. Actual fit certificate is not transfer. A later alternative may distribute across **distinct keys jointly across strata**, or add explicit observed action-margin constraints without sacrificing support, with separately locked seeds and a complete no-regression criterion. Next CIII: scalable sparse full-rival terminal-margin solver (detached, no owner write), orthogonal to this negative action-bank replacement. This complements rather than duplicates the main branch's detached sparse verifier for terminal-nullspace credit.

## Evidence

- [Repeat raw](cam_phase102_native_retry_bank_repeat_2026-12-28.json.gz) SHA256 uncompressed `5525a619853e265396fd946f22b87c489ff455fbeda29364d1de1f379a456be3`; [audit](cam_phase102_native_retry_bank_repeat_audit_2026-12-28.json).
- [Fresh raw](cam_phase102_native_retry_bank_fresh_2026-12-28.json.gz) SHA256 uncompressed `f16753396b782e5627fa2aecc0ca371f9e93a8e0a42a5171b9911962b2365038`; [audit](cam_phase102_native_retry_bank_fresh_audit_2026-12-28.json).
- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tools.probes.cam_native_retry_bank_probe --seeds 1237 1249 1259 --out /tmp/cii.json`; `python -m tools.probes.cam_native_retry_bank_audit /tmp/cii.json --out /tmp/cii-audit.json`.
- G3_tested=false; release_permitted=false. No runtime source change from CI; only new probe/audit/selector and tests.

Validation: unchanged exact runtime already passed CI local **3463 CPU + 1006 NightLab**; new focused actual bank/phase tests including independent raw archive re-audit **11 passed** (2.70s). Compile/diff check PASS. Remote CI separately monitored. Research branch only.
