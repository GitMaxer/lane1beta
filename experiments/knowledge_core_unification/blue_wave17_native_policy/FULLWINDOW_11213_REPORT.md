# Wave17C fixed-window causal repeat, seed11213 (NO-GO content, positive availability)

Exposed same seed and source fixture, identical shape2×128, same 36 balanced ordinary spiking/hippocampus lessons/arm, same 18 free cases/arm and 50257 registered vocabulary. Only explicit IntegrationConfig(language_full_window=True) changed relative to adaptive window; no release adaptation, no rescue/target masks. Actual full windows cause 360 training ticks +360 evaluation ticks per arm = **2880 physical ticks** (original adaptive protocol 1008); equal clocks inside profile, not equal clocks across profiles. Exact rollback.

| arm | content+EOS /18 | eventful /18 | learned EOS/18 | W applied path |
|---|---:|---:|---:|---:|
| stock |0|18|18|22.656065|
| source |0|18|18|23.671068|
| whole-Gram sham |0|18|18|24.292034|
| dense |0|18|18|23.671068|

**All outputs immediate EOS, empty, zero content**. Adaptive stock had0/18 eventful, source18/18 and sham17/18; full window alone rescues stock, removes geometry-specific availability disparity in this fixture, not evidence of better source law. Source/sham W path difference2.56% within5%; identical outcome. Bound/dense transport and actual native response parity maintained. Current model has learned signal/STOP expression but not content. Mechanistic next: actual CA3 bank and ONSET content credit, separate module profile; shape-only as another control. No forced target/phase, no release/default. For full raw verified decision ledgers use compressed receipt; no claim of archived full score arrays. The probe for confidence carrier starts independently after completion.
