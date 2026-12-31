# M95 — controlled rich input energy under learned overlap microfields
Same actual HAPT grouped raw teacher, 4 M93 source panels, equal K×D rich slots. Learned overlaps repeat some coordinates selected by independent measured branch voltage correlations; match total rich input square per query to untransformed field, no renorm of prefix. Shuffled overlap uses same multiplicity and count but randomizes coordinate identity, also matched energy. Unmatched overlap included for diagnostic.

35632 native isolated ticks, 51200 local training ticks.

|layout|V MSE|spike Hamming|Mesh MSE|contrast spike MSE|rich input sq|
|---|---:|---:|---:|---:|---:|
|contiguous|0.302649|0.009253|0.0003313|0.014965|45.5305|
|learned_overlap|0.258211|0.007140|0.0002323|0.012353|90.6609|
|learned_overlap_matched|0.290556|0.008438|0.0002793|0.014130|45.5305|
|shuffled_overlap_matched|0.287220|0.007011|0.0002167|0.011926|45.5305|

Matched total physical input square is not measured energy; compare matched layouts only for representational effect. Independent teacher remains exactly same across layout arms. JSON M95_ENERGY_MATCHED_LAYOUT_RESULTS.json.
**Negative specific routing claim:** learned matched does beat contiguous modestly (spike .00844 vs .00925), but shuffled overlap matched is stronger on all five mean physical metrics (.00701 Hamming, .0002167 Mesh, .01193 contrast spike). Thus the source-calibrated coordinate identity is not proven beneficial; redundancy/layout itself is promising. Do not select learned overlap for native default.
