# CSA30 — exact affine transport of G73 nested triangular source cells

**Decision: useful compact geometric envelope for a fitted map, not a certificate of predicted target truth.** G73 simplex cell topology gives tighter support than the universal same-bit tangent box, and common-source joint support avoids double-counting correlated uncertainty. FIT-adaptive box can be tighter where it covers, and full-coordinate inference far faster when full source observations available. No graph, HKB/native changes, target reconstruction, automatic source identity or serving default.

## Source geometry and exact support

Uses existing G73 `TriangleEnvelope` / `triangular_envelope` directly (root commit `b351963787f8e053b4fe4f2318e957f512aad208`; original geometry source SHA256 `23fca721b0e7530c4846c4a542c56132e24c04a251c4ea4abb37060d77831a3d`). Local reproduction used exact G73 source module in a temporary dependency overlay, not duplicated in this commit. Validate triangle code↔vertices exact; G73 dyadic child orientation retained. Tangent plane `x=p·S`, S existing orthonormal simplex embedding. Actual sensor descriptor pairs standardized by FIT actor-weighted source moments and mapped by fixed stable three-logit softmax `[z1,z2,0]`, producing four observed triadic facets for 8D. Same source encoder/full tangent coordinates for every model/cell control. The map is affine in these simplex tangent coordinates, not in raw descriptor space. No clipping, no unseen target information in encoding.

An explicit product of triangular cells has vertices `V_f∈R^{3×2}`. For fitted affine map `y=t+Σ_f x_f M_f`, cell image is exact Minkowski sum of transformed triangles, generally *not* a zonotope. Direction u exact mathematical support is:

```
min = t·u + Σ_f min_v (V_f[v]·M_f·u)
max = t·u + Σ_f max_v (V_f[v]·M_f·u)
```

No product-vertex enumeration in serving. Vectorized min/max and reduction with conservative bounded float64 forward-error pad and outward rounding; independent slow exact rational oracle over represented float64 constants and test brute vertex products. Box image is a zonotope; box controls use same support implementation and same bits. Code/vertex mismatches rejected. Fixed universal box is tight axis-aligned bounding rectangle of entire simplex tangent plane, 2^depth bins each coordinate. Strong FIT-adaptive box uses observed FIT tangent min/max plus fixed10% range margin, refuses out-of-domain actual source rather than clipping. Explicit conservative interpolation guard fixes boundary cancellation (one nextafter insufficient near zero). Same input code budget `2×depth×facets`, depths2/4/6=16/32/48 bits (2/4/6 logical bytes); full exact source tangent representation8×64=512bits. Depth/domain/encoder policy shared, not free per-record metadata.

**Common-source correlation:** one actual `SourceCell` object mapped independently to two target affine chart maps B and C, then joint output uses `[M_B,M_C]` applied to that same cell. For mixed direction `(u,v)`, joint extremum uses coefficients `M_B u+M_C v` in each facet, rather than sum of independent per-target interval supports. This preserves exact common-source uncertainty and cancellation. Equal numeric code in a different observation is not permission to correlate distinct sources: joint constructor requires the same explicit source cell object; no identity inference. Joint support is no greater than independent product up to conservative floating pad. Directions tested 16 joint output coordinate axes, eight cross-target contrasts `(e_i,−e_i)/√2`, eight fixed seeded mixed unit directions. Exact fitted map output containment, not actual target observation.

## Real independently split sensor observations

Two official accelerometer-only synchronized datasets from CSA27/29: [MHEALTH UCI319, DOI10.24432/C5TW22](https://doi.org/10.24432/C5TW22), CC BY4.0, 480 actual disjoint 2s simultaneous windows, and [PAMAP2 UCI231, DOI10.24432/C5NW2H](https://doi.org/10.24432/C5NW2H), CC BY4.0, 256 actual simultaneous common-action windows from subjects101–108 (see CSA29 provenance, missing action exclusion, creator paper citations). No ECG/HR/gyro/other channels parsed; three distinct accelerometer views of same recorded window/person are not independent witnesses. Fresh seeds MHEALTH15013/15017/15031/15053/15061/15073, PAMAP215101/15107/15121/15131/15137/15139, rotate which of three sensor devices is observed source and which two are actual targets; 36 cases. Five FIT/two CAL/three HELD MHEALTH actors, four FIT/two CAL/two HELD PAMAP2; eight known/four held actions and five known/three held actions respectively. Actor partitions disjoint per split, repeated splits/views not iid. No person identification or clinical inference.

FIT source-only file and physically separate target files, source encoder and target ridge fraction selected by whole-FIT-actor holdouts, **fold-local raw source encoder, tangent normalization and target normalization**, refit all FIT. Each target learned affine map same actual FIT source rows, raw→tangent FIT-only, target-normalized output. Joint affine coefficients fixed before CAL/HELD target files read. All predicted source outputs and cell support bounds committed before independent CAL/HELD target audit. No target values or HELD action labels used by codec or fit. CAL evaluates learned map only (mean-gain ≥5% vs FIT target mean all18/18 per dataset), not tuning cell geometry or certifying truth. HELD map outputs and actual targets assessed separately. 648 arm/scope rows across 3 codecs×3 depths×36 cases×2 scopes.

## Exact containment and width at equal input bits

Across all codecs/depths/cases, **1,056,768/1,056,768 mapped actual directional values contained**, and 2,568/2,568 independently rational endpoint inequalities checked (max conservative outward gap5.20e−11 in normalized target units). Exact represented-vertex support and source containment are geometry facts only. Actual target truth often outside, because learned map risk not included.

Held **whole unseen action** mean interval widths, compare only common observed cohort (FIT-adaptive box may refuse). Widths in FIT target-standardized units; source/target actual map fixed per case, target coordinates never used to tighten bounds. Mixed includes eight cross-target contrasts plus eight random directions.

|Data, input bits|Triangle axis/mixed width|Universal box|FIT-adaptive box|
|---|---:|---:|---:|
|MHEALTH16|4.725/3.816|5.540/4.515|2.944/2.375|
|MHEALTH32|1.181/.954|1.385/1.129|.736/.594|
|MHEALTH48|.295/.238|.346/.282|.184/.148|
|PAMAP2 16|2.139/1.787|2.622/2.175|1.507/1.253|
|PAMAP2 32|.535/.447|.655/.544|.377/.313|
|PAMAP2 48|.134/.112|.164/.136|.094/.078|

At32 bits triangle vs universal box axis width reduced14.7% MHEALTH/18.4% PAMAP2, mixed15.5%/17.8%. Triangle and universal box encode every held-new source row (864/864 MHEALTH,432/432 PAMAP2). Strong FIT-adaptive box narrower where accepted, but only721/864 and400/432 (−16.6% /−7.4% coverage), exact OOD refusal; no hidden clipping. This is a genuine width/coverage tradeoff, not universal triangle dominance. At each depth common-source mixed support width about `.583` (MHEALTH) and `.605` (PAMAP2) of independently summed two target images, reductions41.7% and39.5%; cross-target contrast ratios `.456`/`.469` (54.4%/53.1% reduction). Exact common-source cancellation also checked by synthetic identical map and opposite target directions. Same source code different cell object refuses joint composition. Code precision reduces uncertainty width by known geometric powers, not model error.

## Learned-map error explicitly separate

Full-coordinate baseline exact same FIT affine maps, exact tangent input (512 logical bits), no code uncertainty, prediction output is point. Real target RMS known/held-new MHEALTH `.429/.935`, PAMAP2 `.673/.639` regardless of source cell depth; independent CAL numeric mean gain≥.05 all cases. These are learned sensor forecast errors, not source representation error. At 32 input bits, actual target vector satisfies all32 transported directional constraints only11/864 MHEALTH triangle,22/864 universal box,5/721 FIT-adaptive box; PAMAP2 0/432 triangle,0/432 universal,0/400 adaptive. At48 bits zero complete target truth containment in both datasets/all codecs, despite mapped actual coordinate containment exact. At16 bits wide triangle constraints include309/864 MHEALTH,27/432 PAMAP2 real targets; width alone not calibrated truth bound, no residual padding claimed. **Never conflate exact affine cell image with true target knowledge.** No missing observed coordinate fill, no forecast generated from absent source cell, no target claims outside measured support.

## Cost and qualification

Logical shared model arrays1536B including two target maps, target normalizations and FIT source encoder. Per actual 8D source query full exact tangent input64B versus 32-bit cell4 logical bytes plus shared policy. Materialized source triangle vertices192B versus box256B, FIT-adaptive domain128B shared policy (actual instantiated box object also retains a 128B domain copy for validation); materializing all transformed triangle vertices for joint16D output would1664B versus box2176B (computed geometry volume; implementation derives support directly without storing output vertices; transient Python image objects also copy affine arrays and are not a measured RSS saving). Output axis interval32 floating endpoints256B, larger than source code; transport-on-demand only when bounded geometry needed, no invented storage savings from materialized arrays. Source FIT numeric bytes10,240 MHEALTH/5,120 PAMAP2; query9,216/4,096; target FIT doubles20,480/10,240; actual source file/setup and FIT/CAL/HELD target files charged. Median full-coordinate map batch~.047ms/.040ms vs triangle32-bit support batch~141ms/57ms, universal box109ms/46ms, adaptive box101ms/42ms; includes Python exact rational audit subset, not optimized whole runtime. **No latency benefit claimed.** Read/compute budget only useful if precise local support needed and compact source representation already available. No learned-map truth certificate or HKB/native activation.

## Reproduction

```
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_triangle_transport --mhealth /path/to/mhealth.zip --pamap-descriptors /path/to/pamap2-sync-descriptors.json --shards /path/to/goa-triangle-transport
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_triangle_transport
```

Requires existing G73 `goa_orange_integration.triangular_facet_geometry`. Compressed results preserve code width, source coverage, shared vs independent directional support, learned target truth containment separately, exact-rational audit counts and actual measured cost. Only candidate geometric transport, no graph or runtime activation.
