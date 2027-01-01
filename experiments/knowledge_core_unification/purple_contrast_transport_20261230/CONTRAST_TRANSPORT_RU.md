# Следующая гипотеза: транспорт различимости в пространство реальной конкуренции, не увеличение D само по себе

**Статус:** read-only diagnostic + prospective mechanism. Не runtime replacement, не новый teacher, не новая authority. Common checked 68afe63 Wave12, Purple initial beda3bc. Prior P77 shows actual source/context read changes but same first selected token; P68/70 distinguish real global competition from a selected rival/local margin. P89–P94 are ongoing independent experiments, separate from this archived audit.

## Причинная идея из исследований

- [Kaufman et al., Nature Neuroscience (2014), DOI 10.1038/nn.3643](https://www.nature.com/articles/nn.3643): в реальных monkey motor-cortex recordings подготовительная активность может изменяться без движения, если компоненты популяции компенсируются в наблюдаемом downstream readout. Это мотивирует проверять, в каких направлениях различие влияет на фактическую передачу, а не только на norm/cosine. Авторы определяли пространства на движении и независимо проверяли preparation ([первичный текст](https://pmc.ncbi.nlm.nih.gov/articles/PMC3955357/)); не считать физиологическое motor read аналогом `W` языка без проверки.
- [Elsayed et al., Nature Communications (2016), DOI 10.1038/ncomms13239](https://www.nature.com/articles/ncomms13239): actual preparation и movement activity occupy distinct, nearly orthogonal population subspaces, connected by lawful subsequent dynamics. Для Ziwago это гипотеза о phase-specific routing/credit: разделить различимость подготовки и реализованную конкуренцию, не добавлять фиксированную внешнюю кнопку вывода или forced EOS.
- [Bernardi et al., Cell (2020), The Geometry of Abstraction in the Hippocampus and Prefrontal Cortex](https://pmc.ncbi.nlm.nih.gov/articles/PMC8451959/): CCGP tests on entire held conditions differ from random trial decodability; their subjects experienced all conditions, so held decoder test is not necessarily novelty to organism. Good diagnostic but not new-fact acquisition. P87 now gives counterbalanced new role/filler worlds and explicit held group split, necessary for actual verification.
- [Mastrogiuseppe & Ostojic, Neuron (2018), DOI 10.1016/j.neuron.2018.07.003](https://pubmed.ncbi.nlm.nih.gov/30057201/): theoretical low-rank recurrent model links structured connectivity to low-dimensional computation. Modeling inspiration, not own biological evidence. A narrow, condition-dependent source-to-read transport can be compared at same total representational/tick/weight budget; no automatic expansion or arbitrary globally low-rank restriction.

Biological observation ≠ proof Ziwago has such an output-null geometry. In particular with 516→50,257 linear vocabulary scores, matrix W may have full row rank, so large change in observed read may be detectable in many logits while discrete winner unchanged. Neither identical winner nor small share of score energy proves exact W nullspace. We need measure actual **task-relevant contrast** and full global decision using genuine archived outputs.

## Actual P77/P60 archive: stricter two-rival analysis

Fixed P60 native A144 raw SHA256 `db5667b2b3ba7d8cd3c7d035d0b158a894e7911f50a64a50743df28cc8dc1b7f`, 22 ordinary fact-mode panels, exact 8 pairs already defined by [P77 actual archived audit](../purple_unsupported_epistemic_localization_v77/RESULTS.md). Same literal source key and selected row/q; different genuine context occurrence, actual input/read/full-score, distinct evaluator target, same actual winner for both. `p77_contrast.py` validates raw, actual 50,257 finite FP32 score bytes per row/SHA and winner, uses only posthoc evaluator targets. Exact two independent replays match `P77_CONTRAST_DIAGNOSTIC.json`. No live change, training, or target fed to inference.

For opposite target tokens A and B in two contexts, let `d_A = score_A(A) - score_A(B)`, `d_B = score_B(A) - score_B(B)`. Define midpoint bias `b=(d_A+d_B)/2` and signed context half-modulation `h=(d_A-d_B)/2`. Proper two-class opposite choice is iff `h>|b|`, equivalently `slack = h-|b|=min(d_A,-d_B)>0`. Even this is only necessary for both contexts to actually win the **full vocabulary**, not sufficient (third competitor and EOS). The calculation is exact as real-number arithmetic on the recorded FP32 scores; not inference or authorization.

Measured results:

| Metric | Actual archived pairs |
|---|---:|
| Distinct full score vectors, same winner |8/8|
| Context change in intended target-pair direction (`h>0`) |5/8|
| Proper opposite two-target sign crossing (`h>|b|`) |**0/8**|
| Both global first choices correct |0/8|
| Median absolute midpoint bias \(|b|\) |1.102844|
| Median signed half-modulation \(h\) |0.044725|
| Pair crossing slack |all negative, approx −2.992…−.571|
| Median energy of target-pair contrast / centered full-score change energy |.0035148 (0.35148%)|
| Absolute target-pair contrast rank among 6 pairs of actual 4 trained content IDs |[2,2,3,2,2,1,3,6]|

**Important control:** for uniformly sampled distinct coordinate pairs in any fixed centered `V`-dimensional vector, the expected share along the unit difference direction is exactly `1/(V−1)`; for 50,257 logits ~.0000199. The observed median share is roughly177× this mathematical reference. It is not a measured random native comparator or population nullspace. Correct pair modulation is often among the largest learned content contrasts (ranks above), yet cannot overcome pre-existing midpoint preference and global competitors. Thus the evidence is not simply “role signal disappeared” or “the output is null”; it is that *actual role/context modulation does not cross the competition boundary*. No independent owner, fact acquisition or causal attribution to W alone. P91 independently corroborated0/8 crossing,5/8 direction,8/8 same winner.

Derivation of uniform-pair baseline: for centered z with sum zero, `sum_{i<j}(z_i-z_j)^2 = V ||z||²`. Divide by number `V(V−1)/2`, then by2 for the unit-norm pair direction `(e_i−e_j)/sqrt(2)` and by `||z||²`, producing `1/(V−1)`. It cannot replace biological randomized control because vocabulary columns have structure and target selection is not uniform.

## Proposed next mechanism — conditional contrast transport, not direct logit control

1. **Instrument the actual chain**: legitimate source occurrence + actual current role/edge/fact lease; keep exact original BPE/source anchor. Record q→mixture→raster/spikes→actual read→all native scores and real clocks, separate ONSET/CONT/STOP. No target IDs in free driver. At teacher or evaluator only compute before/after `b,h,slack`, target-vs-EOS and target-vs-strongest global rival, contrast geometry with native row reads. Same source across complementary contexts must preserve actual observed current scope; unsupported/ambiguous type does not receive authority from geometry.
2. **Local learned transport** (prospective, not executed): condition the existing physical source/binding pathway using a small bounded role×phase-specific transform learned *only* on actual admitted current teacher events, rather than broad amplitude or directly choosing token. Initialize identity/orthogonal within the existing width; version and gate by source/role evidence; learn local transport parameters via observed teacher opportunity, preserving exact protected old source/role rows. Supervisory contrast objective measures crossing slack and true rival/global/EOS after actual native pathway, not an external answer map. Transformation may use native afferent/binding features, not write W scores directly or look up a target at inference. If training scope or old A not acquired, do not train experimental mechanism. Type suggestion ≠ grant. A fixed global nuisance projection would contradict P78; no owner-specific basis transfer without actual held validation.
3. **Preregister comparisons**: same exact initialized owner, stock (unaltered), generic phase modulation, role-deranged matched norm/angle/dose sham, one source-conditioned candidate; compare realized physical windows/ticks and W updates, not merely nominal hyperparameters. Keep latest shared Wave12 width-stable binding distinct (P90) and actual P87 stock acquisition gate (P89). Do not combine source/width/phase until single intervention first qualifies. Select transport from FIT genuine acquired A, CAL independent complete source/role groups, fix before held; no external labels in live input. Test true old/new exact content + actual natural EOS, same-prefix opposite length, eventless/unknown/conflict separate. Source-conditioned contrast crossing alone insufficient; require globally correct native first and full complete answer, old retained and unknown not unsupported, actual dose and exact full restore. Flat default off.
4. **Failure criterion**: if `h>|b|` changes but stronger third competitor or EOS still wins, candidate is diagnostic only (P70 already showed this). If apparent gain from increased event availability only, classify conditional. If same source type assumption relies on fixture or invalid current lease, no authority. Do not select thresholds/seed/extra retry until success. Proposed causal operation must improve actual native read/semantic result versus strongest matched sham, not just arbitrary direction energy or highest rank. If no acquisition from P87 stock, localize first physical failure first.

Reproduce archive-side diagnostic (no new native runs):

```sh
python p77_contrast.py /path/to/exact/P60/a144.jsonl.gz /path/to/P77/results.json --out diagnostic.json
cmp P77_CONTRAST_DIAGNOSTIC.json diagnostic.json
```

This mechanism hypothesis is additional to the 24-package roadmap M03/M05/M11/M13. It is informed by the actual biological measurements above and exact native archive; no claim that Ziwago already has biological cortical output-null dynamics. The full next wave reports P89–P94 separately.
