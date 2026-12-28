# Initial physiological availability: learned A blocked, then recovered

## Native outcome
Source parent 696c56466253edc8117c8ef17ed668a579e908b9; native runtime c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a, 4x256 CPU, full 50,257 GPT-2 BPE, 36 A teacher pairs and 360 physical training ticks per arm. Known 1913 and 1907 diagnostic replay, not an independent fresh efficacy sample. No B learning.

Each cell exact A (correct first token **and native learned EOS**)/available first-token event, out of 8 A cases (4 heldout). Quiet = real awake zero-input ticks, no retraining; release enabled except explicit no-release.

| seed / order | stock | no release | quiet 2 | quiet 8 | zone Ado zero | intracellular Ado zero | both zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1913 balanced | 1/1 | 1/1 | 8/8 | 8/8 | 8/8 | 1/1 | 8/8 |
| 1913 mirror | 7/7 | 2/2 | 8/8 | 8/8 | 8/8 | 7/7 | 8/8 |
| 1907 balanced | 6/7 | 7/8 | 7/8 | 7/8 | 7/8 | 6/7 | 7/8 |

Both quiet doses and zone intervention recover all four *heldout* A on 1913, including seven formerly eventless cases for balanced. 1907 restores access to the previously silent row but another eventful wrong answer remains (3/4 heldout exact). This is reversible expression, not new acquisition.

## Causal distinctions
- Native quiet2/8 preserve measured W, CA3 bank, Mesh representation/connection weights, router, FF/FB/REC, inhibitory and dendritic weight hashes. The 18 interventions all qualified and restored entire observed owner exactly; each individual free group returned to its pre-read owner. Do not equate quiet with sleep. Quiet has physiological effects, including on slow homeostatic threshold.
- Setting the actual outer zone adenosine concentration to zero at the same owner without a physical time advance is sufficient to fully restore 1913. This is diagnostic, not a recommended deployment or deletion of normal homeostasis. Native A1 gain at each cortical tick is 1/(1+(ado/.35)^2), and cortex copies zone ATP/adenosine into pyramidal pools (moe_cortex.py:3367–3384). Across all 24 A rows, local-only intervention has identical actual decisions, complete observed rank/distribution receipts and captured neural steps as stock; dual removal is identical to zone-only on all 24. Local pre-read zero is overwritten by the upstream owner before neuronal stepping; it is not an independent biologically sustained receptor-blockade test.
- Quiet2 does **not** lower mean zone Ado: on 1913 balanced approximately .14564→.14646, quiet8→.14738. Hence quiet recovery is not attributable to adenosine clearance alone. For example zone 3 slow theta_base −51.25→−55.67 mV after quiet2. Need isolate homeostatic baseline vs A1 release/other state dynamics prospectively. Native fast ALIF release alone is insufficient on balanced, essential on mirror (no release drops 7→2).
- Captured actual first-decoder-position pyramidal spikes summed across 8 A query trajectories, including native recovery windows: 1913 balanced 50 stock, 593 quiet2, 1126 quiet8, 974 zone-zero. Different first-position window counts are reported: 88,48,48,48 pool-step observations respectively; these are total counts, not matched per-tick rates. Each 1913 balanced quiet2 query has positive maximum voltage margin over threshold (min +.897mV), vs stock min −.460mV. Acute zone removal increases spiking strongly, which is a reason for stability controls, not reason to disable Ado.
- No general CA3 or continual learning fix is established. Tests isolate availability and expression on known A, not stability through B, fresh seeds or 16x1024. The next controlled study should separate matched quiet duration and homeostatic threshold trajectory from native A1 gain, then validate on fixed new seeds; do not make a default change yet.

## Qualification
336 complete native free checks / 2,492 actual eval ticks; 1,080 training ticks, 212 scored updates. 30 restored free panels (each 4 initial/120/240/360 full panels, then 6 A-only); 18 exact intervention restores. 336/336 actual native source receipts and 336/336 cue receipts qualified; no partial checks. All three CPU guards exit 0. 192/192 historical native rows exact excluding newly appended read-only measurements and release flag; all nine historical train credits, W/bank/clock/Ado exact. Initial whole-owner digest exact for all three; post-training whole-owner instrumented digest differs, so no whole-owner historical parity claim. Within-owner rollback exact.
See preregistration, raw gzipped receipts, guard logs, SHA256SUMS, driver.py, audit.py and run.sh. Reproduce from repository root with `run.sh <python> <public-GPT2-assets-root> <fresh-output-directory>`; prior class-credit instrumentation is reused unmodified.
