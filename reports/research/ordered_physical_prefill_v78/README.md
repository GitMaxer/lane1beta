# V.78: actual physical prompt-chunk trajectory resolves native collision, not language

Research-only. Primary motivation: [Hippocampal ensembles represent sequential relationships among an extended sequence of nonspatial events](https://www.nature.com/articles/s41467-022-28057-6), Nature Communications 2022; [Acquisition of temporal order requires an intact CA3 feedback system](https://www.nature.com/articles/s42003-019-0494-3), Communications Biology 2019; [Kanerva, Hyperdimensional Computing](https://redwood.berkeley.edu/wp-content/uploads/2018/01/kanerva2009hyperdimensional.pdf). This is a new bounded engineering intervention, not direct reproduction of biology or VSA binding algorithm.

V64/V71 actual native color-order prefill collision caused native admission refusal. V36/V38 altered selected query geometry, and matched-angle sham performed as well or better. Here keep original native CA3 selected pole q and final decoder query **exactly unchanged**. Split actual prompt BPE vectors into four contiguous equal-sized chunks, normalize each bag vector u, present physical chunk pole proportional to normalized(q_unit+.35 u). Existing native preparation sequence receives [q,c1,c2,c3,c4,q] before actual native motor step; repeated-q same-clock control, reversed-chunk control with exactly same vector multiset and final motor anchor. No label, token mask, output score, selected CA3 ID or default code change. Native physical preparation 2 ticks baseline, 7 each candidate. Same owner state rollback and actual native qualifying prefill/teacher/free calls.

Two fresh native full Flat owners seeds1693/1697, 50 public tokenizer differential checks, 6 training prompts and 4 heldout prompts per seed/arm. Baseline and repeated control actual native duplicate prefill refusal **both seeds**; no bypass and no score assigned. In conflicting matched reverse-color pair the first native teaching feature difference norm was exactly zero for both seeds and equal-clock repeated control. Ordered trajectory generated distinct native prefill in all six prompts per seed; conflicting feature distance .00492/.00479. Reverse-order control also resolved collision (.00274/.00691). Remaining noncolliding pairs had larger differences ~.048–.064.

| Arm | Physical acquisition ticks | Actual free ticks | Free complete / cases | First token correct | Both-order pairs |
|---|---:|---:|---:|---:|---:|
| Native |168|0|not admitted|n/a|n/a|
| Repeated q |228|0|not admitted|n/a|n/a|
| Ordered chunks |228|140|0/8|4/8|0/4|
| Reversed chunks |228|146|0/8|4/8|0/4|

852 actual teaching acquisition ticks, 286 actual free clocks,16 actual independent heldout free rollouts. **Physical prompt content variability, not merely extra dwell, resolves the exact observed prefill collision.** However, reversed control resolves too and no complete free answer or paired correct response; no evidence of order-specific semantic advantage. Strong result is actual causal representation separation, not language quality. Further investigate native physical chunk width, state retention and causal supervised transfer under equal budget; do not activate.

Reproduce `python tools/probes/deep_research_v_ordered_physical_prefill.py --assets /tmp/lane-public-gpt2 --output-dir reports/research/ordered_physical_prefill_v78`. Unit tests `tests/test_research_ordered_physical_prefill.py` 2 passed. Public BPE, 287 registered outputs; no G3/private or full vocabulary claim.
