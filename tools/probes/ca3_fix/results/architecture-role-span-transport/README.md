# Stage29 — variable-width learned lexical/role span transport
Fresh 2141/2143 with two-BPE train name spans, heldout lengths 3 and 5 BPE with
same taught first-name answer and new object; paired source-only calibration on
separate two-BPE actor names and object, no heldout forms or answers. Actual
native span map learned anchor/bijection, width-calibrated phase residual only
vs entire recognized span transported before CA3. Unknown grammar passes
through. No BPE identity reassignment, no prompt-to-answer lookup. Source pin
c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a.

| Seed | Arm | Exact full /16 | Train /4 | Heldout /12 | New longer spans /8 | First events /16 | Same event physical read hash /8 |
|---|---|---:|---:|---:|---:|---:|---:|
|2141|phase only|11|3|8|6|15|3|
|2141|pre-CA3 paired span|12|3|9|6|14|8|
|2143|phase only|9|2|7|4|13|2|
|2143|pre-CA3 paired span|8|2|6|4|12|8|

All 8/8 same-event active/passive source and native read hashes identical
in paired route per seed, including all 4 longer-span pairs at each. Phase
residual already transports source at its own branch (calibrated token
equivalence 8/8), but original CA3 inputs differ; only actual pre-CA3 routing
gives exact physical agreement. Actual new compound-span heldout accuracy
does not improve, still 6/8 and 4/8 respectively. Both opposing actor correct
4/8 each arm/seed; role flip both correct 4/8 at2141,0/8 at2143. Existing
failed trained active answers also propagate to paired passive counterparts.
128 actual native free observations, 898 evaluation ticks, 1440 actual training
ticks / 282 scored updates, eight exact restore groups, all four guards exit0.
Same calibration/initial/schedule and actual raw receipts. This establishes
learned source span transport beyond fixed-width token roles, not spontaneous
grammar acquisition or universal composition. Preserve as candidate
representation component; qualify event admission and transfer separately.
