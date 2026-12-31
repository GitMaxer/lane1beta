# HMCE-B1/B1c: coordinate representation, classification and identity are separate

## Scope
Synthetic measurement only; no organism runtime, teacher answer IDs, public data, GPU or deployment. B1 preregistered before any run, then a separate B1c source-twin falsification preregistered before its fresh seeds. Identical allocated model, latent and gallery sizes within each width. Padding includes even unused dense mix matrices: this is a matched *budget*, not proof of intrinsic storage savings. Effective encoder nonzeros and actual fit/predict elapsed times are recorded. Category vocabulary cardinality grows with block width while observations remain fixed, hence this is a joint capacity/evidence stress, **not** dimension-only scaling. Typed channel grouping is supplied by the measurement design, not learned automatically. Exact observed role/context combinations excluded from training/calibration are selected via a fixed modular partition; no heldout labels at inference. Random-label control independently mismatches static semantic label assignment and generates random role/context labels; identity texture is actual synthetic sensory evidence even there.

## B1 fixed 64-scalar budget (8x8, float32)
Each of 3 seeds, 3 widths, 3 families, 6 modes (162 arms) completed. Model 123,680B at64, 312,864B at128, 887,840B at256; all modes each equal at same width. Latent bytes 256/512/1024, full36-entry gallery 9,216/18,432/36,864B. 3/3 tests PASS (0.23s); full run5.163s, peak44,040KiB. Any timing comparison is this implementation, not hardware throughput. No performance-policy promotion.

|64-dimensional mode|Independent held block exact|Independent multi-label exact|Independent changed-context identity top1|Correlated held block exact|Correlated identity top1|
|---|---:|---:|---:|---:|---:|
|A typed continuous|64.1%|28.8%|100%|79.6%|100%|
|B forced one-hot|75.2%|0.8%|46.3%|78.9%|29.6%|
|B independently multilabel|98.2%|95.8%|50.5%|99.3%|43.5%|
|C hybrid|64.6%|19.0%|97.7%|79.3%|96.8%|
|Dense PCA|75.7%|32.7%|100%|87.9%|100%|
|Dense supervised|85.9%|56.9%|63.0%|94.5%|54.2%|

Raw results include every individual seed, per-axis exact, macro bit F1, full 8-axis row, known-combination/held-combination, identity and empirical thresholds. B1 random-negative block exact8.3–10.1% at8 classes; multilabel0, continuous identity still100% because sensory fingerprints remain. B1 width16/32 independent Bmulti block exact75.3/47.7%, A56.9/39.6%; no evidence capacity expansion alone succeeds without more observations. Hybrid independent unknown impostor acceptance18.1% and correlated23.6% despite 95% CAL impostor cutoff; small calibration not an OOD guarantee. No hybrid dominance. Dense PCA remains the strongest simple identity-preserving control and often stronger than A in semantic recognition.

## B1c: fresh equal-role/context semantic twins
96 actual synthetic twin pairs (3 fresh seeds; 32 pairs each). Different persistent identity textures and independent measured noise; shared true category labels across all8 channels. Independent same-source query view and changed role/context view, separate FIT64/CAL32/TEST64 identities. Equal model and latent budget; gallery size differs from B1 (64 entries,16,384B). No mode selected, no B1 changes. Runtime0.408s, peak36,304KiB.

|Mode|Exact gallery twin byte collisions /96|Exact query twin collisions /96|Same-context identity top1 /192|Changed-context top1 /192|Semantic block exact, same|
|---|---:|---:|---:|---:|---:|
|A typed|0|0|192|192|52.0%|
|B forced one|20|20|89|101|72.9%|
|B multilabel|93|94|96|96|79.6%|
|C hybrid|0|0|192|188|45.3%|
|Dense PCA|0|0|192|192|63.3%|
|Dense supervised|0|0|165|151|58.3%|

Bmulti also collided90/96 changed-context query twins and had186/192 same-context true-vs-twin score ties. A deterministic function of an identical latent cannot distinguish different identity keys without additional evidence; this is a direct constructive counterexample to treating categorical functional recognition as identity. Forced onehot is not a fix: noise breaks some exact collisions without recovering correct identity. Conversely continuous vectors preserve physical identity in this synthetic world but do not necessarily classify functional roles accurately. Learned categorical class mapping requires observed labels; B1 does not show autonomous classification. The hybrid loses category resolution through folded half-width hashes, and a mixture of PCA/semantic coordinates is not enough to prove a superior knowledge core.

## Next design implication
Use independently addressable identity/role/source/context coordinates; never use a category-only representation as an authority key. Keep categorical sets and continuous source identity separate even if compressed in same total memory. Next fair test should hold class count fixed while scaling blocks, compare a factor allocation with learned class-specific sparse codes and explicit independent identity chart, and stress old identity/semantic updates. Independent multi-label readouts are more faithful than forcing a single category when roles overlap. No default, native or broad semantic promotion from either experiment.
