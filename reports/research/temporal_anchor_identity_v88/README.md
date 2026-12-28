# V.88: multiple actual temporal native episodic anchors for visual identity

Primary sources: [Gradual changes in hippocampal activity support remembering order](https://pmc.ncbi.nlm.nih.gov/articles/PMC2104541/), [Hippocampal mechanisms for context-dependent retrieval](https://pmc.ncbi.nlm.nih.gov/articles/PMC2253492/), [Time-resolved neural reinstatement and pattern separation](https://pmc.ncbi.nlm.nih.gov/articles/PMC6077719/). Research-only engineering analogy.

V79/V84 visual DHT unstable under gain fluctuations and deletion. Use actual causal fast gain input, fixed physical bin anchors20/37/54 from one native source trajectory (no future-derived timestamp alignment). For each stored recording write three actual informative native CA3/EC/DG/context episodes to the same receiver, each native ID bound to known source identity on actual successful write. No generated identity or native vote authority. Detached current native DHT receipt checked; soft4 full scoring of all resident addresses. Single middle anchor, aligned mean over same phase, any-phase max then mean, or strict aligned minimum. Same physical source view/receiver for comparisons; multi-anchor uses 3x conceptual single-anchor resident records. Fixed exploratory .4 score floor/.1 gap (not calibrated). Query at same absolute bins even when delayed 8 bins; test whether any-phase matching tolerates misalignment.

Two fresh owner seeds1823/1831,90 new actual N-MNIST recordings (exclude V75/79/84 names/content hashes),60 stored identities/30 novel,180 actual native DHT writes,30,240 physical native source ticks,1,522,030 event presentations. All views have all 3 anchors. Each row 60 stored/30 novel:
| View | Middle top1 / correct-wrong-novel false | Aligned mean | Any mean | Aligned min |
|---|---:|---:|---:|---:|
| base |60 / 60-0-2|60 / 60-0-0|60 / 60-0-0|60 / 60-0-0|
| onset delay |1 / 0-1-0|1 / 0-0-0|1 / 0-0-0|3 / 0-0-0|
| fluctuation |50 / 22-0-1|60 / 49-0-0|59 / 48-0-0|58 / 18-0-0|
| dropout |35 / 32-1-1|52 / 34-0-0|51 / 34-0-0|32 / 13-0-0|

Multiple actual phase anchors improve observed identity top1 and selective results under gain fluctuation/deletion. Mean provides more coverage than strict min; any-phase not superior and **all fail onset delay**. This points to explicit event-relative anchor timing or multi-window alignment, not an unrestricted grant of vote authority. Zero observed false accepts for these mean modes on small correlated views only, not a population guarantee or release. Memory cost and source timing limits explicit; no native default or actual semantic vision claim.

Reproduce: python tools/probes/deep_research_v_temporal_anchor_identity.py --assets /tmp/lane-nmnist --prior-classifier reports/research/nmnist_transfer_v75/raw.json --prior-identity reports/research/nmnist_soft_transfer_v79/inventory.json --prior-identity reports/research/nmnist_selective_calibration_v84/inventory.json --output-dir reports/research/temporal_anchor_identity_v88. Unit tests test_research_temporal_anchor_identity.py 2 passed.
