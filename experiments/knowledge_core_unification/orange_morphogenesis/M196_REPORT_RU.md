# M196. Измеряемые знаковые эффекты естественных человеческих описаний
220 фактических motion clips,437 unique captions,6 subject-disjoint FIT/CAL/HELD split,732 actual held captions; target purely numeric integral body-local X/Y movement and net root yaw. MMM orientation roll/pitch/yaw per https://sw.pages.h2t.iar.kit.edu/mmm/core/classMMM_1_1MotionFrame.html. No direct mapping from direction words to meaning provided; model learns co-observation with real measured frames. Physical thresholds .35m X/Y, pi/4 yaw; neutral is not direction. BPE/word/n-gram HDC tied to source motion, equal per-clip weighting.
| geometry | continuous Y MSE matched/deranged | strict X correct/wrong | strict Y correct/wrong | strict yaw correct/wrong |
|---|---:|---:|---:|---:|
| native64 |.738/.960|0/0|124/3|3/13|
| position-HDC512|.853/.997|0/0|139/11|4/6|
| word sparse|.678/1.161|0/0|183/25|21/32|
| context sparse|.705/1.120|0/0|197/27|7/3|
| context HDC128|.916/1.103|0/2|120/30|2/12|
| context HDC256|.900/1.231|0/0|142/42|6/17|
| context HDC512|.785/1.147|0/3|174/33|4/4|
Actual lexical geometry correlates with signed physical Y effects. Native64 strict high apparent precision 124/3, but sign distribution imbalanced; MUST measure rare positive/negative separately before semantic claim. X almost entirely abstains; yaw low coverage/high errors. M197 balances signed classes and tests class-specific confidence independent CAL. No inferred real-world fact promotion or execution. Source https://doi.org/10.1089/big.2016.0028.
