# P266 — Separate source identity from lexical salience (actual tokenizer)
66 fixed authored source pairs, official exact GPT-2 BPE vocabulary/merges, 3/3 focused integrity unit tests. Every plan reconstructs native canonical bytes and independently observed IDs exactly, retains immutable ordered byte spans, binds the actual tokenizer asset pin and original source digest, and validates by rebuilding (not trusting a new self-hash). Zero physical ticks and no answer/fact inference.

| View | Differing exact retained-token sequences | Lost contrasts |
|---|---:|---:|
| legacy ≥4 per BPE |31/66|35|
| ordinary ≥3 per BPE (P262 alignment) |51/66|15|
| whole GPT-2 lexical piece content with full BPE span |62/66|4|
| all lexical pieces (soft content hint only) |63/66|3|
| full native BPE stream |65/66|1|
| exact source identity, original byte digest |66/66|0|

The original source contrast with whitespace only is deliberately identity-distinct but native canonical BPE-equivalent; this is not a semantic disagreement. Complete BPE distinguishes punctuation in code A-7/A7 and emoji status; lexical-only does not. Whole-content view still collapses explicit `not` because native CONTENT_STOP has `not`; all-lexical view retains it. Stock filters erase short names, words, codes, English negation, and some multilingual BPE fragments. Whole-span selection fixes many, but neither a heuristic content view nor raw-source uniqueness is comprehension. Source identity is separate side of a VSA router receipt; role/context learning can enrich it, not substitute a dropped source. Future test actual new cue geometry and readout using matched P265; no live hook/default, no claim of an independently learned specialized tokenizer.
