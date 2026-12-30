# HDC35 — key-conditioned rotation recovers recognition, carving adds little

The plain OSC failure of HDC34 is reversible by a context-conditioned signed permutation of each component **before** optional projection. Four fresh independent seeds, complete 48 panels, 13,824 verified decisions with no wrong release. All trace counters = 16,384 B. Counts per condition /128:

| Load | Vocab | Depth | MAP32 | OSC2 plain | R2 only | R2+carve | OSC3 plain | R3 only | R3+carve |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|64|128|4|128|4|128|128|21|128|128|
|256|16|2|126|9|126|127|7|125|127|
|256|128|4|116|7|122|122|11|115|117|
|1024|16|4|79|13|80|86|6|72|76|
|1024|128|2|44|2|36|36|2|35|32|
|1024|128|4|40|4|49|42|5|36|38|

All four M64 panels exactly 128/128 for MAP32, R2/R3 both controls. Float32 MAP vs historical reference float64 winner equals on all 1536 query keys; int8 MAP expands to same exact rank on all 1536. R2 item book 8192 B at V16 vs MAP32 262144 B, compact int8 MAP 65536 B, R3 only 3072 B. These are resident item dictionaries, not total memory; rank2/3 are continuous float32 component books and all have trace. A bit-packed bipolar book would be a stronger baseline tested next HDC36. Mean measured query ms (mixed V/load; same process): MAP32 0.447, MAP8 0.770, R2 0.560, R2+carve 1.083, R3 2.722, R3+carve 3.139. Mean write ms respectively .265/.277/.314/.822/.346/.733. Thus projection does not pay for itself as a default; use the cheaper rank2 rotation candidate as a small-dictionary alternative, not a proven new native memory. At high load all systems lose many answers even with exact authority. No hardware-energy claim. Next: integer bipolar factors with dense exact contraction, bit-packed components, lifecycle checks and same-budget MAP.
