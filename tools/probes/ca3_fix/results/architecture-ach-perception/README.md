# Stage02 — actual initial ACh and perception/physical read
Native source c91c016e, 4x256, real GPT2, full 50,257 vocab; two known diagnostic seeds 1921 and 1961. After identical A360 acquisition, change only actual initial ChemState.ach (.15 or 1.25) and optionally broad chemistry_actuation_enabled gate, before evaluation. No ongoing clamp; ACh evolves during native generation. Same owner exact rollback, W, bank, cortical weights and representations unchanged. No B or efficacy claim.

| Actual free A + EOS (/8) | 1921 | 1961 | onset available |
|---|---:|---:|---|
| stock ACh ~.662 | 8 | 6 | 8/8 each |
| low ACh .15 | 7 | 6 | 8/8 each |
| high ACh 1.25 | 7 | 6 | 8/8 each |
| chemistry actuation off, stock ACh | 0 | 0 | 0/8 each |
| actuation off, low | 0 | 0 | 0/8 each |
| actuation off, high | 0 | 0 | 0/8 each |

Actual raw sensory and transmitted chosen query SHA and selected CA3 identities unchanged on **80/80** cross comparisons; all 80 read and score SHA change. With native chemistry enabled, mean first-read L2 vs stock: low .3412/.3385, high .1826/.1449; actual recorded ACh after preparation remains ~.153 or ~1.248, after first read ~.157–.161 or ~1.243–1.246. 1921 both extremes lose same trained red, all four heldouts remain exact; 1961 both red heldouts still fail with correct selected poles, all eight eventful. Broad gate-off eliminates native first events, not simply wrong tokens, and is not isolated ACh receptor blockade. No evidence that this initial ACh intervention changes upstream semantic identity/cue construction. It affects native physical read, but not enough to recover the tested generalization deficit.

Source: compute_stimulus_vec64 (Flat 2245) has documented ACh weighting but its 3.5×/.25× weights are static length/stop-word rules, not actual ChemState.ach. Separate actual modulation in _raw_neuromod_gains (Flat 2730) and integrated physiology. Biological motivation: [CA1 temporal scheduling of encoding/retrieval, theta and acetylcholine](https://pmc.ncbi.nlm.nih.gov/articles/PMC3715394/) and [CA3 cholinergic encoding/retrieval intervention](https://pmc.ncbi.nlm.nih.gov/articles/PMC321320/); these do not establish Lane1 efficacy. Next test actual input typing/roles and geometrical trajectories. If introducing context-dependent chemistry into cue construction, qualify stock neutral parity and preserve stable identity; do not make ACh a global arbitrary lexical boost.

144 real native free, 1259 physical eval ticks, 720 native train ticks/137 updates. 14 exact groups, 10 exact chemical intervention restores, 144/144 source/cue qualified, 64/64 historical stock raw decision/rank/ticks parity, both guards exit0. No production default.
