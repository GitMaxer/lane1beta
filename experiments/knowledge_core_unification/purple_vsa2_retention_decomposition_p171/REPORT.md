# P171 — Native retention first loss: acquired onset W drift, separate event loss

Exposed replay seed10649 qualified old16 4/4+2/2 held; partial seed10739 old16 3/4+1/2 held. Both old acquisition replayed before new3. 1,143 actual physical ticks. Offline decomposition of raw native full 50,257 logits from actual decoder_input; matched owner state. No runtime W swap or output intervention.

| Seed | Acquired rows eventful both at onset | Old W + new features top1 | New W + old features top1 | Native post top1 | Events lost (all positions) |
|---|---:|---:|---:|---:|---:|
|10649|4|4|1|1|6|
|10739|4|4|0|0|6|

All 8 acquired eventful matched onsets across owners remain top1 with old W and new features. New W and old features top1 only 1/8; actual new W/new features similarly1/8. Acquired onset margin loss is primarily W term (~−1.26 to −2.33), not feature term; EOS positions have different behavior incl feature shift and 12 event losses overall. Both native old free retention collapse to zero. This is evidence for distinct W credit interference and physical event failure, not proof that swapping W would restore free behavior. Exposed replay only, no fresh validation. No default.
