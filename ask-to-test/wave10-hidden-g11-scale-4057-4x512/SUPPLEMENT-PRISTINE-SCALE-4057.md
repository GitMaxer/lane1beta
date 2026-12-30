# Detached supplementary localization: pristine 4×256 → 4×512, same4057 sources

**Measured scale divergence exists before the first native teaching update, despite identical initial W and identical presented 64D input.** This is a stronger temporal localization than the earlier post-training comparison. No native owner was allocated: the script reads only the two already-qualified archived raw runs with exact SHA256:
- base4×256 c1008f8788cd5ccac2d89f729309329dd374412837cbb1e5e31eb1f9fd4af89b
- scale4×512 ed84948327ddd503b1a27f33a8c254bfa216de2d4e42467283e6ee01d2029574

Exact same seed4057, 34 source/teacher rows, observed source BPE/witnesses; different actual native owner shape, actual initial represented full-vocabulary W hash identical **4564294d3fb74e1aa9e73a02fc5b770c1677dfd92883a5e0ee620c3c7363c9d9**. Each of the 128 pre rollouts in each shape restores its own exact pristine owner and initial W. All 128 baseline first decisions per shape were eventful and wrong for these hidden unlearned targets.

## Before teaching: actual input, physical read, free scores

Across all 128 paired pristine reads, raw query, actual CA3 q, CA3 SDR, cleanup pole, selected q AND first presented input have **128/128 byte-identical hashes**. Yet **0/128 first SLL read hashes and 0/128 full 50,257 FP32 score hashes equal**. The first actual full-score winner agrees only 6/128. No teacher update or W drift can explain this initial divergence.

| Pristine contrast (32 paired cases/arm) | Stock | Key-only | Source cue | Common-angle sham |
|---|---:|---:|---:|---:|
| Same first winner | 2 | 2 | 2 | 0 |
| First EOS winner base → scale | 0→0 | 0→0 | 1→2 | 0→6 |
| Same total physical ticks | 32 | 32 | 29 | 26 |
| Same first-position physical ticks | 32 | 32 | 32 | 32 |
| Median SLL-read cosine | .685690 | .685690 | .685919 | .684224 |
| Median actual full-score cosine | .978622 | .978622 | .979077 | .978163 |
| Median actual full-score L2 difference | 10.7642 | 10.7642 | 10.5458 | 10.6009 |

Scores are decoded from actual raw 50,257-element FP32 arrays; winners validated against argmax independently. Although full-score vector cosine is high, small relative score changes alter close top-1 decisions. Example: median winner-vs-next margin base .00921 and scale .00862 stock/key, source .00680→.00661, sham .00769→.01848. Hidden target margins (negative because not yet learned) and EOS competition vary:

| Arm | Median target-vs-best-other margin base→scale | Median target-vs-EOS margin base→scale | Median target rank base→scale |
|---|---:|---:|---:|
| Stock | -.23051→-.22495 | -.00996→-.14867 | 21867.5→21938.5 |
| Key-only | -.23051→-.22495 | -.00996→-.14867 | 21867.5→21938.5 |
| Source | -.22714→-.22884 | -.01826→-.13497 | 24375→26277 |
| Sham | -.24162→-.24041 | -.01368→-.15548 | 28311.5→26476 |

Targets are arbitrary hidden labels, so these are pre-learning score diagnostics, not knowledge. Immediate natural first EOS occurs more often at scale; first-position physical ticks nevertheless exactly match128/128.

## Normalized physical activity — no gross activity collapse

Actual raster shape changes [4,1,256]→[4,1,512], mesh [1,256]→[1,512], physical input64D. Paired archive retains each frame's actual spike, Mesh and input hashes/shapes, active zones, tick, preparation/read position, normalized activity. All 503 aligned frames have different Mesh and spike shapes/hashes; raw hash inequality of different-shaped arrays alone is not a causal diagnostic. Input hashes still agree390/503 aligned frames, active-zone lists472/503.

First-position physical frames total128 each shape, 46,345 positive spikes/131,072 cell-ticks at base (.3535843 positive per cell-tick), 91,987/262,144 scale (.3509026). Actual spikes sum equals positive count in this observed raster. Preparation 256 frames/shape, zero spikes in both. Each arm first-position normalized spike fraction changes only slightly:

| Arm | Base→scale positive spike fraction | Base→scale mean Mesh cell activity |
|---|---:|---:|
| Stock | .353546→.351028 | .466870→.467630 |
| Key-only | .353546→.351028 | .466870→.467630 |
| Source | .353912→.351730 | .467327→.468308 |
| Sham | .353333→.349823 | .466117→.466204 |

Mean per-neuron normalized activity is therefore comparable, not a population-wide suppression/collapse. All-case pooled activity and exact case/role-normalized distributions in JSON. The scale difference is in realized physical pattern/read representation and subsequent scoring, not merely fewer active cells or an initial W mismatch.

## First actual native teacher update and final W

The first actual training pair is the same known teacher source/target, with matching native query and recorded selected row. Training full logit arrays are **not** in the raw writer archive; use actual native credit prediction/loss and writer receipts, never reconstruct missing logits/W.

All 4 first writer W-before hashes are identical across scales. First actual W-after and mesh/local writer-direction hashes differ all4 immediately after first physical teacher application. Actual first content prediction before update is token6162 at base vs35523 at scale in every arm; the second teacher prediction20422 at both. First content losses stock/key 10.81000→10.80099, source10.82897→10.79700, sham10.78326→10.80256. First represented W-applied norms stock/key .2937860→.2938067, source .2937446→.2938047, sham .2937850→.2938103.

Final actual observed post W hashes differ all4. Total actual W path base→scale stock38.17615→38.67825, key38.05741→38.54783, source38.10727→38.63188, sham38.66137→38.34366; the earlier registered within-shape matched-dose gate still passes. Initial physical/read/score divergence is thus already present before W update; subsequent actual native weight updates also diverge. These are separate measurements, not inferred W reconstruction.

## Decision and reproduction

Actual same presented input and same initial W, different pristine SLL read and full score bytes, different first teacher predictions and actual update hash. This localizes onset of scale sensitivity downstream of CA3/presented input, before any teacher-driven update. **It does not causally separate Mesh vs temporal encoder vs SLL contributions**, or identify a unique physiological mechanism; the shape change necessarily changes native population layout and its initialized encoders. Later source-specific advantage disappears by sham catch-up, not a gross event availability collapse. A causal intervention would need to isolate post-Mesh read encoder/credit separately, with actual matched source, physical and learning controls.

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python compare_scale_pristine.py BASE_RAW.jsonl SCALE_RAW.jsonl --out same4057-pristine-scale-contrast-reproduced.json

Independent script validates actual tensor/score SHA, dimensions/finiteness and raw first argmax, exact pristine owner/W, same source and case truth, actual consecutive physical frames and first matched teacher writer. JSON has each paired source's exact hashes/pattern statistics, margins/winners and actual update receipts; no extra owner or external/private data.
