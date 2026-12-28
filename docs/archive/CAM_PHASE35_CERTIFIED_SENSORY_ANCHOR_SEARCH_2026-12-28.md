# CAM Phase XXXV — Decision-certified sensory anchor pruning

Research only, parent 212036b7ce1789695d13ad20495b4e6d88b62fe9. Phase XXXIII's actual pre-grid raw anchor scan recovered owned sensory input identities but examined every resident anchor. XXXV reduces full-vector evaluations while preserving the **exact same threshold/margin decision and actual native returned code**.

## Research and mathematics

- [CertEx: Exact Visual Retrieval at Scale by Certified Exclusion](https://arxiv.org/abs/2610.21325) (2026 preprint), [Zarc: Exact Nearest Neighbors over a Billion Vectors in Seconds](https://arxiv.org/abs/2611.29252) (2026 preprint): quantized screening with exclusion certificates, separate exact source verification. No GPU throughput replication.
- [Exact and Deterministic Patch Descriptor Retrieval via Hierarchical Normalization](https://arxiv.org/abs/2606.27280) (2026 preprint) uses the Cauchy–Schwarz bound on residual inner product. [One-Sided Residual Certificates for Exact Quantized Image Retrieval](https://www.mdpi.com/2078-2489/17/11/1054) (2026) motivates quantization error summaries and measured exact candidate reduction.

For unit directions q,x; choose coordinate subset P by deterministic unsupervised variance of the actual owned anchors, remaining coordinates R. Store FP16 projected x_P^hat, FP64 quantization error ε_x=||x_P−x_P^hat|| and FP64 residual norm ||x_R||. Then analytic upper envelope

```
u(q,x) = q_P · x_P^hat + ||q_P|| ε_x + ||q_R|| ||x_R|| + padding.
```

By Cauchy–Schwarz this bounds the full inner product. Bounded CPU FP64 calculations, conservative 1e-9 padding for rounding within studied width≤2048; actual independent checks verify all tested bounds. Not a formal universal IEEE hardware verification. Order candidates by descending upper envelope; perform exact raw owner cosine until known runner-up rejects, all omitted upper bounds lie below threshold, or all omitted and exact remaining scores lie strictly below the admitted best's margin boundary. Equality is evaluated exactly (tie rejected). If a checked exact score exceeds bound, full exact fallback. Need **same admission decision**, not necessarily exact top-two ranking when upper bound suffices. Source anchor tensors are actual owner references (no dense normalized duplicate). Version stamps and exact stable address/row/source receipts, replaced or mutated anchor causes explicit stale abstention. Index scope read-only, no fake DHT candidate or query target injection. Default unchanged.

Fair full-scan control `raw_scan_only` performs actual full raw cosine without grid/DHT diagnostic work. Certified branch skips those same unrelated diagnostics and does not compute all raw cosines. Bound eval count remains O(N) with lower-rank coordinates; no sublinear claim.

## Actual independent reserve results

Three fresh seeds 271/277/281, width32/128, load16/32/64, three EC additive noise conditions 0/.25/.5. Phase XXXIII locked .75 score/.20 margin without retune. 672 actual native sensory write steps, attested raw episode anchors, 2448 matched actual native hippocampal read steps per arm (7344 across 3 arms). 2016/2016 known identities admitted correctly, 0 wrong, 0/432 unknown source identities admitted under all three paths. Exact actual returned CA3 digest, source, and actual CA1 mismatch match for **4896** certified-vs-full decisions. Three separately trained near-tie native controls (8 writes each) reject ambiguous source in both paths and match actual code. No user/real sensory corpus; bounded generated recognition test, no language or G3.

| Mode | Full-vector evaluations | Bound evaluations | Exact full-vector evaluations saved |
|---|---:|---:|---:|
| Full raw scan |112,896|0|0|
| Half coordinates |2,885|112,896|97.4446%|
| 3/4 coordinates |2,032|112,896|**98.2001%**|

At width 128, three-quarter index requires exactly1008 full dots for1008 known inputs and none for216 unknown (56,448 full-scan hypothetical evaluations). All omitted bounds independently verified against original input vectors; minimum observed bound slack7.71e-6; **zero bound-violation fallback**. Half coordinate 346 and three-quarter 430 queries require no full-vector evaluations. Detached independent fuzz on 3840 random/tie-margin decisions also matches exact scan (pilot exact 36,690 vs245,760, 85.07% reduction); unit includes ties, stale mutation and actual native parity. Actual stale mutation deliberately invalidates certificate; fallback is centered observation, never stale episode.

Actual raw anchor tensor bytes215,040 across18 independent owners. Additional actual index tensor data 76,032 (half) or102,912 (3/4), excluding Python metadata. This uses additional compact indexing storage, not reduced overall storage or RSS. Observed summed actual fair native read times 4.141s full,3.179s half,2.982s three-quarter, scope setup .693/.723/.622s on the tiny concurrent CPU run. These are sample timings, not controlled throughput or GPU benchmark; 98.2% fewer full dots is **not** 98.2% time gain. Full bound scan, index build and actual physical/CA3 work remain. No production scaling, generalization, native Life/G3 or language claim.

## Artifacts

- `cam_phase35_certified_anchor_2026-12-28.json.gz`: raw actual native trace SHA256 `fa6ecda28800a0ffbef439ccb760684f22a077be6773108eb20d475e4a1fdc0b`.
- `cam_phase35_certified_anchor_audit_2026-12-28.json`: independent scores, bounds and native decision audit SHA256 `50272e20a2e3cd4a84e2a097382e1a23a25e121e4f4627ffe6eddc7bcc2b4726`.
- Runtime source SHA256 `fde4403d3a66a772b6b99ddf462da82edc7381dff2526122410f1b75ee52e4a8`.
- Reproduce `python -m tools.probes.cam_native_phase35 --out /tmp/phase35.json`. Single-run artifact uses one near-tie control under `near_tie_control`; archived raw merges three independently seeded outputs and all three controls into `near_tie_controls`. Audit `python -m tools.probes.cam_phase35_audit --input /tmp/phase35.json --out /tmp/phase35audit.json`; fuzz `python -m tools.probes.cam_certified_anchor_fuzz`.

## Regression gates
- CPU contracts + all CAM tests: **3297 passed**, 8 skipped, 15 subtests passed (307.18 s).
- NightLab/native generation: **1007 passed** (79.48 s).
