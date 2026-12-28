# V31 — V19 sleep writer qualification on actual pinned public main

Started ~01:33 UTC. Main exact pin 5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f.
Fresh detached main worktree; V21 stage plus V19 module under
untracked tools/probes package only. No native source edits,
merge, source guard repin, master data or default import.

Native current-version writer gate on actual controlled SWR seam;
V19 native selection and callback structure retained. Main lacks
old research vote-filter hook: V21 diagnostic observe_version_ancestry
now measures stock positive/max support without modifying stock scores.
5 seeds 821/823/827/829/839, 300 actual direct SWR windows, 1200
native selected episode attempts, 730 actual apical writer updates;
zero physical whole-organism ticks because direct controlled sleep
seam, no fake NREM dwell.

| Arm | attempts | current/stale writes | Current apical top /35 | Mean current margin |
|---|---:|---:|---:|---:|
| all |240|23/217|0|-.15681|
| current |240|23/0|18|.02756|
| matched count |240|22/1|17|.02633|
| current seeded |240|222/0|25|.19031|
| matched seeded |240|207/15|24|.17880|

Stock owner selection windows equal for corresponding arms, matched
actual writer counts. All 35/35 historical/current support and
current max support remained visible in stock native vote ancestry,
5/5 contested version route abstained in each arm, mean stock
positive IDs 4.8857. No native evidence filtering or new recall.
Current-version eligibility is a meaningful write-safety guard in
this isolated scenario but **not** a compelling accuracy gain over
matched random (one extra correct). Seeded vs unseeded counts unequal,
so not a matched write-dose comparison. Readout/class accuracy uses
observed native apical probes, not free natural-language generation.

7 focused CPU tests (V19 actual writer gate, fault rollback, matched
seeded window, V21 ancestry). Main runtime diff empty. Reproduce:

```sh
git worktree add --detach /tmp/lane-main-v31 5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f
python -m tools.probes.main_requalification.stage_sleep /tmp/lane-main-v31
cd /tmp/lane-main-v31
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_main_requalification_versioned_sleep.py tests/test_main_requalification_revision_ancestry.py
python -m tools.probes.deep_research.sleep_panel_v31 --output-dir /tmp/v31
git diff --exit-code HEAD -- ziwago
```

Source: [Google Sleep 2026](https://arxiv.org/abs/2606.03979)
motivates consolidated memory but this is Lane's existing physical
writer only, not a Transformer distillation or dreaming implementation.
