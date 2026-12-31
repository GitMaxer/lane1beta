# M39 — actual Flat branch-to-soma bottleneck, centered diagnostic
Base Wave16 6358798, Orange M35 15df1f0.
Same trained widened afferents (M35) and raw independent sensory teacher; physically probe regular vs opt-in centered entire dendritic tree in disposable widened Flat. Stock router unchanged, source revoke exact stock, no decoder/answer target. Centered mode modifies actual stock branch tonic contribution while active (not a drop-in physiology invariant); compare M-only A/B within mode, all matched bound/flat/fixed sham/aligned sham. Record branch voltage V, actual local branch drive and soma voltage along native physical route.
2 independent Flat2×128 owners seed39101/256D and39111/512D, 18 local train and4 held source pairs,16 ticks; **3648 full Flat ticks +8904 isolated local branch ticks**, exact rollback/revoke2/2. Whole Gram max within1e-14.

|width/mode|teacher spike-distinct|bound learned|flat|fixed sham|aligned|
|---|---:|---:|---:|---:|---:|
|256 stock|1/4|1/4|1/4|0/4|1/4|
|512 stock|1/4|0/4|1/4|0/4|0/4|
|256 centered|3/4|2/4|2/4|2/4|2/4|
|512 centered|4/4|3/4|3/4|3/4|3/4|

Bound branch contrast V MSE reduces after local training vs bound0 in all4 owner/mode cases (256 stock5.610→.506, centered3.419→.310; 512 stock1.679→.201, centered1.056→.125). 256 stock teacher soma contrast RMS .31649, learned bound .31649, sham .00192; 512 stock teacher .31562, bound .00134, flat .31562, sham .00156. Centered learned bound soma contrast RMS1.0343/.95745, teacher1.13565/~.9926, fixed sham .46981/.73953; actual distinct count same bound/sham, stock0. Centered **increases excitability/discrimination** (bound1→5 of8, teacher2→7), but sham0→5 also, whole-tree mode changes overall physiology (stock-vs-centered teacher Hamming~.268). Aligned sham same metrics. No specific semantic advantage, do not enable centered or arbitrary gain in normal organism. Next local contrast path that does not alter original stock basal tree; verify physical read and source witness. JSON M39_CENTERED_FLAT_RESULTS.json.
