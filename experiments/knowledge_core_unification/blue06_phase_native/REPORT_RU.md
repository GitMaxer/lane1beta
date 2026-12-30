# Blue06 — joint retention/acquisition 96/96 на двух заранее заданных лексических когортах

**Главный результат:** сочетание статической адаптивной защиты старых решений с фазовой локальной коррекцией teacher error ONSET прошло строгий совместный нативный критерий в двух из двух исследованных владельцев. Ни одного inference-time EOS mask, принудительного ответа, heldout fitting, вмешательства в Mesh/temporal/apical credit или активации default.

## Сравнение
Каждая строка A и B /24; held /16. Ответ должен включать и верный content token, и настоящий learned EOS в free generation. 16 old training source cases + 8 heldout before B strict exact A24; B96 за каждую arm. Native 4×256, GPT2 BPE 50,257, CPU, exact local owner restore.

| Seed | Arm | A | B | held A+B | Actual scored B | Sum applied norm |
|---|---|---:|---:|---:|---:|---:|
| 3089 | stock | 15 | 24 | 13 | 147 | 37.90293 |
| 3089 | slack | 21 | 21 | 14 | 142 | 37.50684 |
| 3089 | phase+slack | **24** | **24** | **16** | 160 | 42.55030 |
| 3151 | slack | 24 | 21 | 15 | 154 | 37.96121 |
| 3151 | phase+slack | **24** | **24** | **16** | 158 | 42.14504 |

3151 John/Jane/David/Mary plus orange/purple/silver/yellow, independently acquired A24. Prior Blue05I historical stock A21/B24 and incomplete slack A24/B21; no use of historical partial owner. Current slack and phase arms completely evaluated and restored. Native stock was not repeated for 3151; it is historical, not same-owner current comparison.

In current paired arms, slack87/96 → phase96/96 (A45→48, B42→48, held29→32 /32). All nine slack errors were immediate eventful EOS, all disappear under phase+slack. No eventlessness mistaken for wrong content or vice versa. Separate teacher-prefix API: phase 8/8 correct old STOP 3089 and 7/8 3151 (one eventful wrong), versus slack7/8 +one unavailable 3089 and 8/8 3151. This separate policy is not the free joint criterion or evidence all teacher STOP perfect. Zero false source authority in negative panels; not proof of correct unknown/ambiguous semantic behavior.

## Mechanism
Same actual original teacher input, original error SHA, gain and pre-W on first B write; local ONSET direction blends 0.5 original error with norm-matched target/EOS direction then exactly rescales to original error norm. STOP and any CONTINUE untouched by phase rule. Both arms use same old 32 actual train first/STOP reads and all 50,257 competitor margin reserves, no heldout reference. 318/318 phase scored writes preserve actual rounded bounds: worst 0 for 3089 and -5.356967e-6 for 3151 (tolerance 2e-5). 188 eventful ONSETs, median target/EOS contrast 1.25623× and 1.27715×, remaining 130 STOP preserve original error SHA. Candidate read direction norm <= original per step. Exact same-owner snapshot/RNG/bank/sidecar/source receipt checks before and after each arm, complete negative authority and prefix checks, 2/2 process exit0.

**Caution:** these are two exposed seeds, not prospectively fresh efficacy data. The phase arm also has higher realized total W update dose (seed3089 +13.45%, 3151 +11.02%, 22 more scored writes altogether). No dose-matched phase sham yet. Phase effect could be mediated by stronger physical event availability and realized cumulative plasticity. Old score-span drift reduction observed for 3089, but 3151 drift increases 6.23534→6.69377 while exact behavior improves: minimizing total span motion is not the criterion. This does not resolve opposing relation context/novel inverse, general long-horizon retention, full-size or GPU, nor establish general effectiveness under new cohorts.

**Historical replay qualification:** 3089 3856/3856 comparable records exact versus Blue05E; 3151 2493/2493 versus overlapping incomplete Blue05I. Cross-process whole-state digest differs, but actual A W, bank, initial anchor, source/epoch same; complete within-process snapshots verify. Comparison excludes start/terminal, local live writer receipt, cross-process owner fields and arm metadata, see compare_replay.py. Original source and diff cited separately; independent full raw current logs archived with round-trip SHA.

## Next, highest-value prospective test
1. Freeze a genuinely untouched lexical seed and criteria before creation. Same acquired owner, stock, slack-only, phase+slack plus **matched-dose control**: calibrate per-phase cumulative budget from train-only control, cap/restrict all candidates prospectively through existing real W writer (report incomplete matching, not invented updates). Include phase-agnostic norm-matched rotation/sham with equal allowed local perturbation and actual terminal realized dose; compare not only accuracy but eventful count and genuine STOP.
2. Run A→B at longer horizon, same-owner exact rollback, strict old/new heldout + balanced pair-opposition, repeated paraphrase and role swap. Separate native availability from EOS and knowledge.
3. Only after prospective qualification, compare current shared source-contrast history + per-source full-vocab interval/null-only recovery versus static slack. Shared Wave4 has independent frontier externally given phase and physical AHP/Ado rescue; do not mix these into this attribution. Use fact paired/inverse criterion, no default or main merge.

## Reproducible artifacts
- [3089 detailed report](REPORT_3089_RU.md), preregistration, two runners, phase component in ../blue_phase_credit, audit and replay scripts.
- JSON summaries, aggregate.json, complete gzip-part raw receipts with raw SHA, per-archive manifest and guard exit. Reassemble with `cat results/SEED.part-*.jsonl.gz > /tmp/SEED.jsonl.gz`; run audit.py with blue_facet on PYTHONPATH and exact venv packages. Split archives verified losslessly (3089 5748 lines; 3151 4249). Candidate exact pin fbec7b3, shared Wave4 e6b2d20 checked; no shared/main writes.
- Actual scope: 672 lessons,6720 training ticks,1118 scored updates,351 free evaluations/2978 ticks,40 separate teacher-prefix/360 ticks. Five complete arms / two owners. No GPU or new native source defaults.
