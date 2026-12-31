# P190 — Corrected exact local population adjoint: training efficacy NO-GO
Four full paired native actual training arms (5,115 physical ticks), both fresh owners, native representation and Mesh updates enabled. Corrected local credit received 198/212 calls, median raw norm .716/.703, median cotangent change 1.340/1.084. Batch encode hook was called zero times on this scalar native training/eval path; do not claim batch training tested. Same underlying native forward, W update, actual spike/eligibility and chemical receivers. P189/P191 verified arithmetic independently.

| Seed | Stock old16 | Corrected old16 | Stock new12 train/held | Corrected new12 train/held |
|---|---|---|---|---|
|10949|2/4 +0/2|0/4 +0/2|0/8 +0/8|0/8 +0/8|
|10957|0/4 +0/2|0/4 +0/2|0/8 +0/8|0/8 +0/8|

10949 corrected old4 transient2/4+1/2, but final zero. New12 stock all16 onset/held eventless, corrected held5/8 actual events but EOS wins all five; new train remains silent. 10957 stock onset eventful all16 but selects EOS; corrected new train all8 emit yellow, two correct onsets then eventless continuation (all eight end silent after content). Held four emit yellow (one correct onset) then silent; four immediate EOS. Teacher correct rank1 2/8 new and1/8 held. Thus improved physical availability/content initiation on some rows, **wrong-identity collapse and continuation still prevent complete answers**. No eligible old retention, no new acquisition, no production activation. Exact numerical correction P194 remains a reviewable mathematical patch, not proof of efficacy. P207 tests bounded existing physical retry on actual replay of these frozen checkpoints, not replacement of onset winner.
