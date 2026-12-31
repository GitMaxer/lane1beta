# Y359 — all-or-none mixed D/E source-qualified batch read
Three actual Y350 receipt owners, 96 held mixed context rows, 3,072/3,072 scalar and native coordinates matched, max difference 1.9984e-15. Current source proofs, root, ordered generator context, and every peer checked before returning any result. Exact learned span cached only for current base root with content hash. Mixed invalid peer, unopened context, corrupted derived span, stale memory and stale plan refused in all3 owners (15 refusals); source revision rebuilt the span and returned unchanged factual outputs as expected. Input order preserved across mixed contexts.
| owner | scalar median seconds | mixed batch median seconds | speed |
|---|---:|---:|---:|
|23801|.48382|.13510|3.58×|
|23803|.59786|.16923|3.53×|
|23807|.49861|.15383|3.24×|
End-to-end detached current-source gateway component, includes issuance/checks; no native runtime acceleration or new physical ticks. 1 local derived cache corruption unit check passed. [23801](audit23801.json), [23803](audit23803.json), [23807](audit23807.json).
