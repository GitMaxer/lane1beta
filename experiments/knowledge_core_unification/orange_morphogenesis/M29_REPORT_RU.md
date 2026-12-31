# M29 — paired local physical contrast, negative specificity result
Base Wave16 6358798, Orange M28 b61f6e4.
M26 compares single episode event target. M29 isolates same 64D cue under source-qualified M A→B sign correction; actual physical teacher independent sensory observations, no class/answer ID. DendriticTree emits actual local branch activity and plateau receipts, held learning disabled. Two same-start exposures are compared; local trace for absolute error uses (e_A,e_B), contrast uses ((e_A-e_B)/2,-(e_A-e_B)/2), causal lambda .8. Both batched into same native DendriticTree.learn calls with real delayed branch evidence; teacher only actual somatic spikes. For numerically identical paired afferents contrast cannot be learned; skip update (after physical exposures), avoiding FP reduction drift. MESH only somatic spikes, no direct read/control for learning.

8 seed/width/receiver/centered panels (29101/256D,29111/512D,29151/29171 × stock/centered), 12 train and 16 held pairs, 1 epoch eta.005, gain.75, amplitude12, ticks16, source-qualified native 64D, same full Gram recoding sham and flat/cue-only. 97280 isolated physical ticks, max Gram 9.99e−16; router Theta frozen on 192/192 M revisions, stale generation refusals192/192, unaffected numeric/proof observations4416/4416. Physical receiver holds local theta fixed across held arms, no speech.

Mean held contrast MSE before→after:
|mode|stock absolute spike/Mesh|stock contrast spike/Mesh|centered absolute spike/Mesh|centered contrast spike/Mesh|
|---|---|---|---|---|
|bound|.17909→.17967/.01236→.01239|.17909→.17735/.01236→.01223|.20103→.18895/.01190→.01032|.20103→.18997/.01190→.01033|
|sham|.15425→.15276/.01040→.01027|.15425→.15370/.01040→.01033|.18884→.18150/.00976→.00899|.18884→.18460/.00976→.00901|
|flat|.18147→.18211/.01257→.01261|.18147→.17900/.01257→.01239|.20618→.19450/.01215→.01056|.20618→.19485/.01215→.01054|
|cue only|.09299→.09299/.00587→.00587|same|.10489→.10489/.00523→.00523|same|

Teacher distinct stock16/16, centered mean14.75/16 pairs; bound contrast post mean15.25/13.25, sham15/14.5, cue-only0. Cue-only has lower MSE because zero difference avoids contradictory random output; this is **not successful reproduction**. Bound contrast improves stock spike3/4, Mesh4/4 (absolute1/4,3/4); centered both protocols4/4, absolute slightly better mean. Bound contrast beats sham stock1/4, centered2/4 by both metrics, and flat close. **No semantic-specific advantage or promotion to native policy.** M29 physical discriminability still not reliable content correspondence. Unit test1/1 checks exact zero contrast no-op, local scope, binary target guard, held frozen. JSON M29_PAIRED_CREDIT_RESULTS.json; run benchmark_paired_credit --assets --out.
