# G53 — negative learned role-read order; close to clairvoyant bound

Read priority is inspired by lower/upper aggregation under partial access
([Fagin, Lotem & Naor](https://arxiv.org/abs/cs/0204046)); no sorted index
assumed or instance-optimal claim. FIT-only 424 B per-context grouped
ridge on observed base differences and current query role norms/upper
bounds. Scores only choose which explicit role to actually read. No
learned value contributes to the candidate distance, certificate or source.
Tests check arbitrary suffix alteration does not change order features,
all emitted geometric choices exact; clairvoyant lower bound is never
exceeded downward by the actual read policy.

CAL frozen gate SHA fa3732c5946dc915db3bd52c656f5495d848596eb30144f75082deeea9e477f2.
24 panels, 2 independent CAL actors per repeated split: **0/24 promotions**,
best model gain range −0.92% to +0.65%, below 2% materiality threshold.
Best non-ridge selected on CAL 47,568 calls vs hypothetical ridge 47,596;
G51 widest 47,616 vs oracle lower bound 46,626.

On 3,456 independent-within-split HELD queries (same MHEALTH actual
motion descriptors with simulated role reads; 8 repeated actor folds):
all read policies 3,456/3,456 exact geometric winners. Widest 71,533
simulated source calls vs clairvoyant lower bound 70,124; theoretical
gap just 1.97% of widest cost. CAL-selected simple policy 71,583,
hypothetical selected model 71,593. Fixed 72,296, FIT mean 71,579,
all four ridge arms 71,596–71,624. Ridge evaluation+scheduling cost
1.55–1.82s vs widest 1.30s total shared-host wall. No learned scheduler
adoption. The stronger result is that a cheap exact geometric bound
heuristic is already near the oracle within this specific product
certificate class; model training is not worthwhile. No HKB/native claim.
