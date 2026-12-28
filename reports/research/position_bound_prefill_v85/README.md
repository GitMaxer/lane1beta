# V.85: position-bound physical pulse, matched-angle bag/reverse controls

Primary context: [Kanerva Hyperdimensional Computing](https://redwood.berkeley.edu/wp-content/uploads/2018/01/kanerva2009hyperdimensional.pdf), [Shift-Equivariant Similarity-Preserving Hypervector Representations of Sequences](https://arxiv.org/abs/2112.15475), [Hippocampal temporal context](https://pmc.ncbi.nlm.nih.gov/articles/PMC2104541/). Research-only specific fixed engineering mechanism, not reproduction of these papers.

V78 content-dependent chunk trajectories resolved certain actual native prefill collisions even reversed physical chunk order, but lacked semantic advantage. Here more stringent: original adjacent color words swapped within same exact BPE bag, 3 training/2 heldout matched prompt families, two fresh native public BPE owners seeds1787/1789. Native q retained exactly, all three extra-pulse arms have same cosine .95 and four actual prep ticks versus two stock. Label-free sum of normalized token vectors: canonical sorted-token bag; forward signed permutation by absolute token position; reverse-position control uses same fixed operators with reversed position assignments. Orthogonalize auxiliary cue to actual q and choose fixed angle, then send [q,pulse,q] through existing native preparation. Native decoder receives unmodified q, identical native CA3 selection, no answer label or output modification.

All six matched training pairs actually have identical native q across opposite orders. Native and equal-angle bag control both preserve exact pulse and first-feature collision in all6/6 pairs, 3 unique prefill hashes per owner vs6 prompts; native proposal refused. Forward and reverse both resolve all6/6 exact collisions, 6 distinct prefills/owner. Actual first-feature difference norm forward .02574–.04230, reverse .02304–.03480. Distinction arises from position-bound content, not angle/extra clock alone; reverse also works, so no correct semantic-order preference proven.

| Arm | Physical teacher acquisition ticks | Actual free ticks | Free complete / cases | First correct | Both orders |
|---|---:|---:|---:|---:|---:|
|native|168|0|not admitted|n/a|n/a|
|bag|192|0|not admitted|n/a|n/a|
|forward|192|116|0/8|4/8|0/4|
|reverse|192|122|0/8|4/8|0/4|

744 actual physical teaching acquisition clocks,238 free physical clocks,16 actual native free rollouts. 50 real BPE oracle checks across owners, fixed287 output columns. Representation separation necessary, not sufficient for sequence skill. Keep admission veto, no development of default path. Focused test_research_position_bound_prefill.py 2 passed.

Reproduce: python tools/probes/deep_research_v_position_bound_prefill.py --assets /tmp/lane-public-gpt2 --output-dir reports/research/position_bound_prefill_v85.
