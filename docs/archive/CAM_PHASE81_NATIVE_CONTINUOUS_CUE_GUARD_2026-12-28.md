# CAM LXXXI: real continuous native CA3 cue reliability guard

## Mechanism
Earlier bit-guard experiments evaluated synthetic width64 cues; real CA3 takes a continuous width128 physical DG-derived cue. Use actual Storkey local native hippocampal writer and real native CA3 recurrence. Capture the precise physical cue, mean-thresholded native raw sign code and actual trajectory. Use the existing target-blind 17 trajectory features plus two continuous normalized signed/absolute cue magnitude features; fit a bounded ridge score on candidate flips from earlier actual source writer labels, never at inference. The guarded native read returns raw code XOR candidate mask whose frozen score exceeds threshold; capture mode returns the native terminal. No memory target/gold ID or stored pattern is accessed by the online selection. Preserve exact physical schedule, raw cue/terminal trajectory and actual writer weights across paired test arms; guards change CA3 output and may change downstream mismatch, so not an end-to-end equivalence claim. Explicit CPU128 scope only; normal native path unchanged outside the experiment.

Research: [Encoded Hopfield representations](https://proceedings.mlr.press/v285/kashyap24a.html) address pattern separability and metastable states; [geometric retrieval phase transitions](https://proceedings.mlr.press/v306/petrova26b.html) depend on kernel and pattern geometry; [sparse Hopfield retrieval](https://proceedings.mlr.press/v235/santos24a.html) relates loss margin/sparsity to exact memory retrieval. [KLR event-driven retrieval](https://arxiv.org/abs/2605.05978) studies a different learned kernel/random-pattern regime, and [controlled attractor dynamics](https://proceedings.mlr.press/v306/zhang26ea.html) a different energy-based architecture. These works motivate raw versus attractor controls but are not implemented as equivalent algorithms here.

## Actual independent audit
Disjoint TRAIN659/661, DEV673, TEST677/683/691; each load16,32,64,96, physical width128, separate actual stored sources. 1,248 actual writer ticks, 1,440+720+2,160+2,160=6,480 real read ticks (last two are matched TEST capture/guard). Actual 100,655 train candidate rows, independently reconstructed feature geometry, ridge and complete development candidates. Development grid ridge .001/.01/.1 and threshold .5–2 (27 candidates), selects maximal bit gain subject to top1 no worse than raw and unknown high similarity <= raw; if none raw-only. Locked .001/threshold.6 enabled, development raw56,040→56,060 correct bits, top1 217/624 unchanged, unknown high2/96 unchanged, 103 selected flips. No TEST labels in fitting/scope.

| heldout actual read | bit correct /239,616 | correct top1 /1,872 known | unknown high similarity ≥.9 /288 | selected flips |
|---|---:|---:|---:|---:|
| raw physical threshold |168,565 (70.348%)|654 (34.936%)|6|0|
| native Storkey terminal |110,938 (46.298%)|142 (7.585%)|1|n/a|
| locked raw + guard |168,684 (70.398%)|653 (34.882%)|6|494|

Tiny net bit increase +119 (0.0497 percentage points) with one fewer correct top1 versus same-read raw. Terminal comparator improves unknown high-agreement count at severe cost to known identification; raw-only is a strong baseline. Development no-loss constraint does not transfer exactly to heldout, record negative. The guard does not meet the intended test no-worse top1 criterion, so keep disabled, not a capacity or language benefit. New target-blind physical guard and training controls are retained research diagnostics. No G3 or real GPU.

Source pin98db69b7a32d1e1bf264018b4778786814d6d44c8b5fe3945c2d861a4884ff1b; [raw gzip](cam_phase81_native_continuous_cue_2026-12-28.json.gz) SHA 315d8cd6bc3bf48b66baa3ff6481ad319e273b9c4fd4500ffb9dab75c62c0477; [independent audit](cam_phase81_native_continuous_cue_audit_2026-12-28.json) SHA 036069feb99809b8959965a4e3ca8fba8e7bb253fba6cd9b7d345399b4061967.

G3_tested=false; release_permitted=false.

## Local gates
Focused 1 passed. Full CPU contract selection plus CAM tests: 3,416 passed, 8 skipped, 15 subtests (406.84 s). Separate NightLab/native generation selection: 1,007 passed (86.82 s), not additive.
