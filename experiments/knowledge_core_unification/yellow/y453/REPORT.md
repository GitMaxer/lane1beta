# Y453 — preserve numeric lexical fragments vs existing consistent ordered residual

Y449 actual source prompts held-3 and held-11 collided **before** CA3 due to short BPE numeric-fragment filtering (same content IDs, raw cue and SLL first coordinates). Test two distinct mechanisms without source/answer lookup: (1) narrow opt-in numeric content preservation using original input IDs, requiring observed stock policy equality; (2) existing native `query_preparation_mode='consistent'` supported ordered residual from actual prompt BPE, preserving CA3 normal context and blending ordered transport into physical preparation. Four matched arms stock, numeric-only, consistent, both, training/inference with same declared mode. The inline training SDR filter remains stock; numeric-only configuration is a limited diagnostic, not full CA3 reindexing. No changed learned output during inference, no forced EOS. Use exact native full-vocab generation probe and independent actual decoder feature capture.

Three fresh seeds 27533/37/39, four separate matched fresh owners each, 40 training +32 native inference ticks per arm = **864 true physical ticks**, 48 full native generation reads, exact runtime rollback. All A phases old correct nonempty naturally terminated, new before acquisition incorrectly same old content. All B old & new **0/24** correct, immediate learned EOS empty.

| source distinction at B | stock | numeric only | consistent | both |
|---|---:|---:|---:|---:|
| distinct raw CA3 cleanup input (3 owners) | 0/3 | 3/3 | 0/3 | 3/3 |
| distinct selected cleanup vector | 0/3 | 0/3 | 0/3 | 0/3 |
| CA3 poles after B | 1 each | 1 each | 2 each | 2 each |
| distinct actual first SLL decoder row | 0/3 | 0/3 | 3/3 | 3/3 |

Consistent and combined exactly matched observed first feature separation for each seed (Euclidean .59350/.18785/.19013; actual prepared queries .31725/.25529/.24595). Numeric-only restores upstream raw cue distinction but ordinary CA3 collapses it, as predicted; no robust downstream distinction. Ordered residual **removes exact source collision** after cleanup without bypassing existing native contextual mechanism, independently on three seeds, but output collapse remains projector-related. Two CA3 poles reflect training memory query after residual transport; do not claim both selected by held cleanup (actual selected vector same). Thus source geometry and protected old/new SLL plasticity must be solved jointly. Next Y454 combine supported consistent route with protected actual-coordinate margins on FIT old/new responses, no held tuning. Actual raw SHA and compact scores in `actual.json`.
