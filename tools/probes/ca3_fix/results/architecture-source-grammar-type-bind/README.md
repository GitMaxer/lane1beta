# Stage68 — early grammatical type × lexical identity; shared EOS bottleneck

Two fresh fixed native seeds2333/2339, four taught outputs, 12 heldout new frame/wording per owner. Source-only two-calibration-filler BPE anchors identify ambiguous surface noun/verb roles, preserve original raw BPE, typed VSA interaction vs stock/additive/constant-type sham; see preregistration. Actual three waves per owner, full GPT-2 BPE50,257 native generation, 256 actual free observations /1394 eval ticks /2880 train ticks /546 updates, 16 exact owner restores. All 128 terminal cases actual first event available and all finish immediately with actual EOS; no content+EOS successes, no joint opposing-type successes. Every source match qualified; unsupported calibration distractors abstain. No output mask.

| seed | arm | actual events /16 | actual exact /16 | actual immediate EOS /16 | detached target top non-EOS /16 |
|---|---|---:|---:|---:|---:|
|2333|stock|16|0|16|11|
|2333|additive|16|0|16|11|
|2333|sham|16|0|16|10|
|2333|typed|16|0|16|16|
|2339|stock|16|0|16|12|
|2339|additive|16|0|16|11|
|2339|sham|16|0|16|8|
|2339|typed|16|0|16|12|

**Actual generation negative.** Detached ranking conditional on excluding EOS is only a diagnostic derived from actual full-vocab rank; it is not produced text, not an intervention, not an inference mask. Type-binding differentiates content strongly in seed2333, but no superiority over stock in independent2339; no robust generative improvement established. Both cohorts localize shared EOS competition as immediate bottleneck, not missing native first events. Stage73 causal train-only teacher read bounded one-column EOS weight correction with STOP protected and equal-norm sham is under test; do not activate any mechanism by default. First-seed checkpoint is duplicated for provenance only and excluded from totals; complete package above counted once.
