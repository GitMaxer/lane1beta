# P343 — sparse support max-rival local bank, exact native parity
295 actual CPU ticks for independent recapture and native replay, same P333 owner/source/physical features. Actual observed local PA weights are supported on **19 of 50,257 vocab columns**. Pack those exact columns and indices, add only their residual to the unchanged full native score vector, still search *all* vocab for rivals, never mask logits. Dense and sparse fit:115/115 same actual rival updates and tau exactly, reconstructed full W bytes/pin identical to P333, all64 actual complete fit-score vectors byte identical, no clipping. Actual free output **44/44 exact complete recorded logit SHA trajectories and outputs/EOS** (held32/32 parity, old6/6, negative6/6). Same semantic held28/32, old6/6, one baseline unsupported emission, zero unqualified adapter.
| Component | Dense local bank | Packed sparse support |
|---|---:|---:|
| Array bytes (not RSS) |6,432,896|2,584|
| Full matched fit elapsed run 1 |0.6210 s|0.2434 s|
| Run 2 (reverse order) |0.5943 s|0.2507 s|
Local array footprint ratio **2489.51×** (19 cols incl int64 indexes), matched median fit **2.46×** faster on actual captured data, exact weight/output/score parity. This is a local component optimization, not total-model memory/speed/energy/GPU. Wider vocab/contexts can increase support; CE updates are dense, and projection clipping was not exercised; qualification must be repeated at high load. Full native vocabulary is always accessible, including native baseline unsupported output; no semantics altered. No default activation.
