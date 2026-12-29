# Interim independent mixed-length native pilot (seed301, four primary arms)
   
**Exploratory; not a qualified pre-GPU corpus.** Fresh seed301 uses disjoint suffix payloads copper (native 1 token) and winter blue lantern (3 tokens), new directed-role fillers and histories. Fixed acquisition reached 5/6 old lexical controls; the last token of the longer response was eventless under empty history (correct first 2 outputs; third physical window had `fresh=false`; finish `no_mesh_event`); no baseline/seed substitution. Nine new role-memory registrations succeeded. All four initial live states match exactly, as do the actual native W/owner/physical state fingerprints at pre-evaluation rollback.

| Arm (same protected W credit) | Factor known complete (before→after) | Factor held-out after | Off known after | Old lexical after | Actual mesh writes | Sum of writer delta norms | Negatives emitting content (of 10) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full native writer | 1/6→1/6 | 0/4 | 1/6 | 6/6 | 24 | 0.39940 | 8 |
| Content-only | 1/6→3/6 | 2/4 | 1/6 | 6/6 | 16 | 0.26759 | 10 |
| EOS-only | 1/6→1/6 | 0/4 | 1/6 | 6/6 | 8 | 0.11249 | 6 |
| Zero/freeze single writer | 1/6→1/6 | 0/4 | 1/6 | 6/6 | 0 | 0 | 6 |

The content-only arm alone rescues a longer actual three-token + EOS held-out form in this pilot. It also **worsens negative content emission**; source authority for negatives remains absent. Old lexical retention reaches 6/6 across all arms, so it is not evidence that content gating uniquely preserves old lexical knowledge. Eight scored W EOS updates remain nonzero in all arms, and every gated writer rejection is verified by exact matrix SHA and zero actual delta. Full native writer and all gates share native other credit receivers. All arms scored eight onset, eight continuation, eight EOS positions; all decisions use the native 50,257 vocabulary.

Total completed primary raw archives: **7,080 physical ticks, 372 SLL updates (96 newly scored role SLL), 44 owner replay instances**, including repeated initial acquisition and rollback probes, no unique-case count claim. Pinned native source digest `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`, same as prior research; CPU torch 2.9.1+cpu. 32 focused pinned native tests and 3 separate gate/budget unit tests passed.

This is one unqualified seed of the prescribed four-seed 24-arm protocol. The count-matched and norm-budget-matched controls are executing from actual stock/content training receipts; no claim that content gating is better than dose controls until measured. Seed302 shared-suffix baseline is also unqualified (2/6 old lexical); retain it and classify eventless versus wrong-token and EOS failure, do not retune. This establishes that broadened acquisition itself is a crucial independent gate prior to GPU, not that any production change is approved.
