# Actual same-pretarget source diagnosis at B360 (consistent 1883)
Fixed A360 acquisition A8/8 and raw preB16 exact; native B120/240/360 control A/B6/0,5/1,4/4. Full owner and RNG restored before each direct first-token call, stock replay exactly matched actual native full-vocab score/read/event/tick on all16 cases. 112 calls (7×16) /558 physical ticks, every case eventful, all target panel and terminal owner restores passed. TDR-off uses explicit native use_tdr=False, not ignored flag; actual TDR norm/candidate count zero in all32 calls across two arms. Full50257 decoder output throughout. 96 separate group-restored free rows/874 eval ticks and720 actual native training ticks/138 genuine scored updates.

| Direct first-token call | A rank1 /8 | B rank1 /8 | B by color |
|---|---:|---:|---|
| stock |4|4|pink4 blue0|
| basal-off |4|4|pink4 blue0|
| core-off |4|4|pink4 blue0|
| bank-off |4|0|pink0 blue0|
| all readout off |4|0|pink0 blue0|
| true TDR-off |5|5|pink3 blue2|
| basal+true TDR-off |5|5|pink3 blue2|

Basal-off exact native read/score 14/16 versus stock; core-off6/16; bank-off0/16. The actual sparse bank is necessary for new-content discrimination in this measured trained state, and basal/core static reference protection is not the key missing function. TDR-off improves onset identification of old and new and reveals both B classes; old mean rank margin remains negative, no conclusion about complete EOS, retention stability, or blanket TDR removal. Follow-up separate real full-generation/training control preregistered (tdr-off/).
