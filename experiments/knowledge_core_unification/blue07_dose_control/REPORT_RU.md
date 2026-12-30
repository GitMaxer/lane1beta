# Blue07 — prospective перенос и строгий контроль фактической дозы

Две заранее зафиксированные новые лексические когорты seed3281/3299, native runtime 87de8c34…, полный 50257 GPT-2 BPE, 4×256 native Flat, CPU. Обе strict A24/24 после A96, до B held0/8, каждый B96 arm на одном acquired owner с exact full snapshot/RNG/bank/sidecar restoration. Не selected на efficacy; оба завершены, 6/6 arms qualified, 2/2 exit0. Shared e6b2d20 Wave4, no main/default. Exact source, artifacts and SHA below.

| Seed | Method | old /24 | new /24 | held /16 | Actual applied W norm | Scored B |
|---|---|---:|---:|---:|---:|---:|
|3281|slack|15|21|12|37.59656|138|
|3281|phase+slack|21|24|15|41.89643|157|
|3281|phase capped|24|18|14|36.35143|153|
|3299|slack|21|9|10|36.78203|143|
|3299|phase+slack|24|24|16|39.38111|138|
|3299|phase capped|24|24|16|36.73480|148|

Combined slack 66/96 (A36/B30, held22/32), phase93/96 (A45/B48 held31/32), phase capped **90/96 (A48/B42 held30/32)**. Full joint 1/2 in each phase arm vs0/2 slack. Real cumulative W dose capped: 73.08623 vs control74.37859 (-1.74%), and every per-phase cumulative writer prefix constrained. No forced events or inference. On seed3299 48/48 at almost identical dose (ONSET28.978530 vs28.978533; STOP7.756272 vs7.803495; deficit0.1284% overall). On seed3281 ONSET underfill1.24512 /30.81312 (4.04%); STOP6.783431 vs6.783433. It is an upper-bound causal dose control, not exact equality of per-event dynamics or a sham-specificity test. Actual scored writes differ. All 301 capped scored writes observe old TRAIN margin reserve and 384/384 chronological reference slot checks satisfy cap within2e-5. Uncapped phase and control also bounded static old margin. Component 2/2 actual cap tests incl zero cap exact W unchanged. Capped onset contrast median1.29844 and1.27622; STOP error exact original. Same-owner rollbacks exact; negative authority denied, not evidence for correct negative semantics.

## Mechanism: from premature EOS to real learned STOP differentiation

All 30 failures in baseline were immediate eventful EOS with correct content rank1 ignoring EOS. Uncapped phase remaining 3 all same condition. Capped phase eliminates **all premature EOS** in both cohorts: all 96 first decisions correct, but seed3281 six new responses repeat olive (token19450) rather than genuine learned STOP. Actual full-vocab STOP scores on those 6: EOS rank2, margin against olive -0.459 or -0.257; both same slots were exact in slack and uncapped phase. This is not a silent continuation or lack of lexical knowledge. Teacher-prefix old STOP separate: at3281 slack4/8 (+3 unavailable,1 wrong), uncapped8/8 and capped8/8; at3299 slack8/8, uncapped7/8 +1 unavailable, capped7/8 +1 wrong. Free joint and teacher policy distinct.

Capped training STOP credit per content not equally distributed: olive reference2.30971, uncapped3.10096, capped1.84347 despite 16 scored vs reference15. Cream1.62762 vs ref1.47269, peach1.82539 vs ref1.48652, violet1.48695 vs1.51451. Total STOP same, but olive underfilled. Hence exact next test: keep chronological global ONSET budget, split STOP reserve by actual earlier training content, no heldout reference; compare global vs content-specific cap, then genuine STOP-vs-content norm-matched phase error as independent factor. Outcome not presupposed, and new exposed targeted cohort distinct from fresh generalization. Need fresh prospective replication plus generic directional sham, balanced opposing relation, extended A→B and full-size/GPU before default.

**Compute** 768 native lessons,7680 physical train ticks,1241 scored updates,402 free observations/3227 eval ticks,48 separate teacher-prefix/441 ticks. Lossless logs 5749 rows each; 3281 raw SHA a90b5fe9591107329c5f51ff9bf62bc0a323796425d767cd6593fd3c7f686e70; 3299 856e1323d4e069aacd67cb7fe32bb408b9ef659bd188c71892727990e4ce12f7. Audit summary, aggregate, failure_attribution and stop_localization scripts/results. Reassemble gzip parts `cat results/SEED.part-*.jsonl.gz > /tmp/SEED.jsonl.gz`; audit with exact repo pinned helpers and venv. No GPU or main/shared changes.
