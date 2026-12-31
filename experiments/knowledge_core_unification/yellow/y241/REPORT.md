# Y241 — geometry-selected erasure redundancy

**Detached layout planner.** Three new seeds 11317/11321/11329, 96 real source-backed states, two widths, target erasure .25/.375/.5, five packing methods, 12 new common held-coordinate masks each, 90 panels / 103,680 slot×mask outcomes (correlated within pages), zero wrong recovered values. One focused exact source materialization/stale test. Calibration uses six disjoint random masks and only layout, never hidden content. Compare recovered slots out of 3,456 per cell and mean signal payload over three worlds.

| Width / erasure | Redundant | Balanced | Dense | Cap-only | Geometry cal | Geometry payload vs stock redundant |
|---|---:|---:|---:|---:|---:|---:|
|256/.25|3456|3456|0|2700|3456|16,384 vs16,384 B|
|256/.375|636|180|0|636|3456|19,797 vs16,384 B|
|256/.5|0|180|0|3420|3447|24,576 vs16,384 B|
|512/.25|3456|3456|0|2280|3456|16,384 vs16,384 B|
|512/.375|48|648|0|48|3456|20,480 vs16,384 B|
|512/.5|0|648|0|511|3456|24,576 vs16,384 B|

**Important:** adaptive packing improves recovery by changing redundancy, not by inventing missing degrees of freedom. At 37.5% erasure, 100% measured recovery on both widths with +20.8%/+25% signal payload vs redundant. At 50%, 99.74%/100% with +50% payload. At 25%, existing redundant/balanced already equally successful and simpler; geometry plan no benefit. 256/.5 cap-only is nearly as good at lower payload; 512/.5 geometry dramatically outperforms cap-only at same payload. Mean geometry planning/materialization cost 137–441ms depending width/mode, extra directory bytes tracked, full owner/Atlas unchanged. No worst-case reliability guarantee, iid random erasures only, no source authority or native activation. [Raw panels](results.json), [protocol](PLAN.md).
