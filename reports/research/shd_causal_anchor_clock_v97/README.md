# V.97: actual SHD acoustic temporal anchors, isolated false-onset stress

Primary context [Gradual changes in hippocampal activity support remembering order](https://pmc.ncbi.nlm.nih.gov/articles/PMC2104541/), [Hippocampal temporal context](https://pmc.ncbi.nlm.nih.gov/articles/PMC2253492/), [Scalable event-by-event processing of neuromorphic sensory signals](https://arxiv.org/abs/2404.18508). Research-only cross-modality mechanism test, not a trained biological model.

V94 visual onset-relative anchor timing repaired delayed identity. V97 transfers frozen aligned mean soft4 floor.4 gap.1 to fresh actual SHD audio-event train recordings (artificial cochlea spoken digits, no audio reconstruction). Exclude prior V39 pilot/reserve,V40,V41,V47–50,V52,V55,V56,V74 and V77 train sample IDs. Speaker-aware class/sample selection, not speaker-disjoint classification because identity task uses stored same-recording views. 80 accepted new source identities,50 stored/30 novel, one duration exclusion, 2 fresh source/receiver seeds1951/1973. 4 receiver clocks ×3 actual anchors per identity =600 actual native DHT writes, same75 residents per receiver/owner;57,600 actual native physical source ticks unchanged. Same native source trajectory captures clocks at their prefix-observable selected bins. Original physical index, onset-relative from first nonempty bin, event-count, and new confirmed-onset at third consecutive nonempty bin with no backdating. Anchors16/31/46. Actual native current read receipt and actual episode ID map enforced. Base, onset delay12 bins, interior gap12, 2-channel dropout, isolated artificial false-onset prelude (one .04 input in one randomly predetermined channel at bin0 before actual delayed recording; causal gain may amplify that prelude). No true onset supplied.

Each view 50 stored and30 novel:
| View | Absolute top1 / selected correct | Onset clock | Event count | Confirmed onset |
|---|---:|---:|---:|---:|
| base |50/50|50/50|50/50|50/50|
| onset delay |2/0|50/50|50/50|50/50|
| interior gap |50/50|50/50|50/50|50/50|
| dropout |40/15|40/15|37/13|42/23|
| false onset |2/0|2/0|2/0|50/50|

All modes zero observed wrong or novel-false selections in this small correlated panel, no missing anchors. **Confirmed causal onset transfers the successful timing mechanism to actual acoustic events and uniquely repairs isolated false onset50/50 versus simple onset/event2/50 top1 and zero selected**. No clock skips, and additional 3× anchor storage relative to single-anchor. Confirms limited engineered perturbation class, not arbitrary prelude noise, calibration risk or semantic speech. Next independent harder prelude burst/continuous-noise reserve and modality generalization; no default activation or native language vote authority. Updated clock preserves original V94 modes and adds explicit confirmation. Tests test_research_causal_anchor_clock.py 2 passed.

Reproduce: python tools/probes/deep_research_v_shd_causal_anchor_clock.py --assets /tmp/lane-shd --prior ... (twelve prior SHA-verified sample inventories listed above) --prior-idle reports/research/idle_legendre_v77/raw.json --output-dir reports/research/shd_causal_anchor_clock_v97. Raw inventory and results provided. Dataset available from original Zenke Lab; source recording bytes not published.
