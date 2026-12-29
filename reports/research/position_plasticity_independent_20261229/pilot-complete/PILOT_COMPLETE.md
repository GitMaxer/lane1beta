# Independent position-dependent core plasticity: complete fixed CPU pilot

Completed native receipts **24/24**, explicit failed entries 0. All planned entries resolved; no seed substitution or held-out optimization. 47,656 actual physical simulation ticks, 2,388 native SLL updates including 624 new role SLL, 264 repeated verified owner replay instances. Focused native suite32 and gate unit tests3 passed, not full CI. CPU only; no production/default or GPU promotion.

## Fresh mixed-length acquisition is unqualified
- Seed301: content token lengths [1, 3], 5/6 old free literal complete before role teaching; qualified=False.
- Seed302: content token lengths [2, 3], 2/6 old free literal complete before role teaching; qualified=False.
- Seed303: content token lengths [1, 3], 4/6 old free literal complete before role teaching; qualified=False.
- Seed304: content token lengths [2, 3], 0/6 old free literal complete before role teaching; qualified=False.

## All fixed arms, factor/off cues and actual dose

| Seed | Arm | Factor known after | Factor held-out | Off known after | Old lexical after | Negative content after | Actual mesh writes | Path norm |
|---|---|---:|---:|---:|---:|---:|---:|---:|
|301|Full writer (protected W)|1/6|0/4|1/6|6/6|8/10|24|0.399398897|
|301|Content-only|3/6|2/4|1/6|6/6|10/10|16|0.267591490|
|301|EOS-only|1/6|0/4|1/6|6/6|6/10|8|0.112486636|
|301|Freeze single writer|1/6|0/4|1/6|6/6|6/10|0|0.000000000|
|301|Phase-blind count match|1/6|0/4|1/6|6/6|8/10|16|0.269532022|
|301|Phase-blind norm budget|1/6|0/4|1/6|6/6|8/10|24|0.267591484|
|302|Full writer (protected W)|0/6|0/4|0/6|1/6|10/10|28|0.414556762|
|302|Content-only|0/6|0/4|0/6|1/6|10/10|20|0.273669942|
|302|EOS-only|0/6|0/4|0/6|1/6|9/10|8|0.122017389|
|302|Freeze single writer|0/6|0/4|0/6|1/6|9/10|0|0.000000000|
|302|Phase-blind count match|0/6|0/4|0/6|1/6|10/10|20|0.321988897|
|302|Phase-blind norm budget|0/6|0/4|0/6|1/6|10/10|28|0.273669919|
|303|Full writer (protected W)|0/6|0/4|0/6|4/6|6/10|24|0.404043951|
|303|Content-only|0/6|0/4|0/6|4/6|6/10|16|0.233444680|
|303|EOS-only|0/6|0/4|0/6|4/6|6/10|8|0.170560769|
|303|Freeze single writer|0/6|0/4|0/6|4/6|6/10|0|0.000000000|
|303|Phase-blind count match|0/6|0/4|0/6|4/6|6/10|16|0.274916651|
|303|Phase-blind norm budget|0/6|0/4|0/6|4/6|6/10|24|0.233444675|
|304|Full writer (protected W)|0/6|0/4|0/6|0/6|4/10|28|0.415046802|
|304|Content-only|0/6|0/4|0/6|0/6|6/10|20|0.278721038|
|304|EOS-only|0/6|0/4|0/6|0/6|4/10|8|0.131447963|
|304|Freeze single writer|0/6|0/4|0/6|0/6|3/10|0|0.000000000|
|304|Phase-blind count match|0/6|0/4|0/6|0/6|4/10|20|0.304963973|
|304|Phase-blind norm budget|0/6|0/4|0/6|0/6|4/10|28|0.277210766|

## Pooled descriptive outcomes (unqualified seeds, not confirmatory)

| Arm | Factor known | Factor held-out | Off known | Old lexical | Negative content |
|---|---:|---:|---:|---:|---:|
|Full writer (protected W)|1/24|0/16|1/24|11/24|28/40|
|Content-only|3/24|2/16|1/24|11/24|32/40|
|EOS-only|1/24|0/16|1/24|11/24|25/40|
|Freeze single writer|1/24|0/16|1/24|11/24|24/40|
|Phase-blind count match|1/24|0/16|1/24|11/24|28/40|
|Phase-blind norm budget|1/24|0/16|1/24|11/24|28/40|

Matched controls (realized receipt residual, not configured knob):
- Seed301: content write count 16, count-control 16 (delta +0), norm path residual -6.51925802e-09; count-control path relative residual +0.725%.
- Seed302: content write count 20, count-control 20 (delta +0), norm path residual -2.32830644e-08; count-control path relative residual +17.656%.
- Seed303: content write count 16, count-control 16 (delta +0), norm path residual -4.65661287e-09; count-control path relative residual +17.765%.
- Seed304: content write count 20, count-control 20 (delta +0), norm path residual -0.0015102718; count-control path relative residual +9.415%.

## Interpretation and boundaries

Seed301 conditionally localizes an EOS/continuation writer distinction beyond mere count and cumulative local path norm: content gate signed target-vs-EOS margins at actual matched legitimate prefixes i2 and i4 cross positive while other arms remain negative. See matched_margin_audit.json. This is post-hoc interpretation of two recovered cases, not a held-out tuning rule. Old lexical retention does not uniquely improve, and negative content generation may worsen.

Stock acquisition failures separate three mechanisms: seed301 one genuinely eventless continuation; seed302 eventful wrong first content identity plus later eventlessness; seed303 repeated-token eventful wrong continuation; seed304 shorter wrong first token and longer true premature EOS on all histories. See stock_alias_audit.json for actual matched discrete versus physical read hashes. Seed304 same discrete sequences across differing targets do not imply exact physical aliases: presented input, physical features and full logits differ while recorded CA3/prediction hashes coincide at observed matching prefixes. No hidden-state equivalence claim.

Source authority check: 576/576 known owner matches across repeated before/after and cue modes; 480/480 expected no-owner matches on negatives, negative nonempty heads 0. Discrete physical motor correctness and negative output calibration remain separate.

The decisive gate is initial mixed-length acquisition, not universal activation of content-only writer gating. The fixed pilot cannot be promoted because no seed met the preregistered acquisition qualification. Reserve 305–308 extension for a future fixed independent confirmation, not re-tuning on exposed seeds. A distinct exposed acquisition-stage experiment is specified in ACQUISITION_DIAGNOSTIC_PLAN.md / ACQUISITION_COMMANDS.md. At snapshot of this primary pilot that acquisition diagnostic has not yet been run; report any later diagnostic separately.

All results are actual native CPU execution, with paired initial live fingerprints and exact recorded rollback. Compact public summaries, deterministic evidence excerpts and raw receipt SHA manifests only. No opaque weights published, no GPU/ASIC or full-repository CI claim. Runtime source digest matches overnight pin.
