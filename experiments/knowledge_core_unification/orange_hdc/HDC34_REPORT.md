# HDC34 — strict negative result for repeated fillers in OSC

Primary ICML 2026 [Pence et al.](https://proceedings.mlr.press/v306/pence26a.html) describes a compact component dictionary plus fixed-order recognition tensor. Our independent stress is different: repeated fillers, every source has an opposite-order conflicting path, all trace counters fixed 4096 float32, 4 seeds × 3 loads × 2 vocabularies × 2 depths × 32 × 5 modes = 7680 verified decisions. All released results have exact source commitment and no wrong release. Models are synthetic, no native contribution.

| Load | Vocab | Depth | Ordered MAP | OSC2 set | OSC2 ordered | OSC3 set | OSC3 ordered |
|---:|---:|---:|---:|---:|---:|---:|---:|
|64|16|2|128|14|13|18|11|
|64|128|4|128|7|8|28|33|
|256|16|4|126|8|7|14|20|
|256|128|2|111|2|2|0|1|
|1024|16|2|77|8|7|7|5|
|1024|128|4|39|0|1|0|1|

Counts /128. Each trace is 16,384 bytes. At vocabulary 16 resident item books: MAP 524,288 B, OSC2 8,192 B, OSC3 3,072 B. At vocabulary128: 4,194,304 /65,536 /24,576 B. The MAP reference codebook was incidentally upcast to float64 by NumPy division, though the trace stayed float32. An intended float32 book would halve its memory; HDC35 explicitly compares both and checks ranking parity. Roles are procedurally generated, not resident; QR/SVD and temporary candidate arrays are additional costs. This benchmark holds trace bytes equal, not total storage as in the paper. Do not equate its negative result with refuting the paper's independent Gaussian model. Projection alone preserves repeated filler structure across random contexts; adding position to role atoms cannot overcome strong same-filler similarity. Set mode exactly maps reversed paths to identical subspace, a mathematical ambiguity. Position-aware mode distinguishes reversal geometry but has poor recognition in this panel. Test a new context-conditioned signed rotation before carving (HDC35), to restore local component decorrelation while retaining a small item codebook. No default integration.
