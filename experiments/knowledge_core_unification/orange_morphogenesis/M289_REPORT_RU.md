# M289 — sequential innovations carry physical temporal order better than cumulative state

Three new full native candidate Flat289101/111/121, four distinct HELD actor sequence queries each, 36 sequential 16tick physical horizons without reset between. Source current HKB inferred steps; instead of cumulative state difference (M284), emit `D_h = predicted s_h - predicted s_(h-1)` preserving actual physical magnitude scale. Offline true observed successive state changes teacher; compare direct forecast innovations, cumulative matched magnitude, wrong actor and reversed innovation order matched per-horizon norm, zero. 6960 native ticks+192warm,12/12 exact native replay, fixed cue/Θ and current source generation.

| Mode | branch MSE | Mesh MSE | spike hamming | physical input L2²/segment |
|---|---:|---:|---:|---:|
| Actual recursive innovations |.497825|.000330071|.0019260|1.839019|
| Direct innovations |.616847|.000334945|.0020006|2.253917|
| Direct matched |.509936|.000331676|.0019531|1.839019|
| Cumulative matched |.927791|.000236580|.0015327|1.839019|
| Wrong actor matched |1.263888|.000517443|.0028687|1.840128|
| Reverse order matched |.875701|.000711700|.0039605|1.839081|
| Zero |.741200|.000392453|.0027398|0|

Correct temporal innovations vs reversed sequence **−43.2% branch error**, 3/3 independent organism means,31/36 intervals; actual dose matched within0.004%. Wrong actor branch −60.6%,31/36, zero −32.8%,26/36; cumulative matched branch −46.3%,20/36,3/3 means, but cumulative aggregate Mesh/spike better. Direct matched near tie; actual wins just10/36 and1/3 organism means. Predicted incremental numeric horizons1/2/3 .044116/.098649/.100174 vs zero .156561/.087658/.088716; later stepwise changes still weaker than zero numeric, so not an assertion of precise future trajectory. Actual reverse order also changes final field, cannot isolate enduring order memory; M295 same-final-field+zero-tail paired control underway. No device energy or language claim. [KIT](https://doi.org/10.1089/big.2016.0028).
