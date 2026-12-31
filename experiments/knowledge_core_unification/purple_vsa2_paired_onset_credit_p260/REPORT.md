# P260 — Native paired onset credit: transient benefit, not durable acquisition
Matched two fresh independent seeds, all six arms complete, 2,581 actual CPU physical ticks (1,536 training + 1,045 evaluation). Same exact baseline/runtime and GPT-2 assets as preregistration. The local halfspace protects genuinely observed earlier onset target-vs-EOS margin from the next native EOS W update; norm-matched stock is a strong comparator.

| seed | arm | wave 8 known/held | wave 16 known/held | minimum observed margin delta |
|---|---|---|---|---|
|11971|stock|0/4, 0/2|1/4, 0/2|−0.5291|
|11971|paired|4/4, 2/2|0/4, 0/2|−4.77e−7|
|11971|normmatch|1/4, 0/2|2/4, 1/2|−0.4532|
|11981|stock|0/4, 0/2|0/4, 0/2|−0.5154|
|11981|paired|4/4, 2/2|2/4, 1/2|−1.79e−7|
|11981|normmatch|0/4, 0/2|3/4, 1/2|−0.4444|

**NO-GO**: both paired arms temporarily learned all six free responses at wave 8, but lost acquisition by wave 16; the norm-matched comparator was stronger at final. Mathematical local credit works, but protection of one physical phase margin alone is not sufficient for stable learning. Training and evaluation traces included. No runtime/default activation, no inference veto, no additional GPU claim.
