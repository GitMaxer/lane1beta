# RFC-29 — Locality-Matched Paired Microprobe Calibration & Evidence-Covered Fiber Navigation

Status: prospective, research-only, stacked on RFC28 fa2b4e12124588e0bcad8245853aeb2cb07d883f, issue #104.
No new outcome has been used to select the layout or thresholds.

## Hypothesis and physical scope

RFC28 native held data found no certificates for 12 selected actions even though 19/48 independent panel observations passed local forecast qualification. Cross-fit nearest-anchor median chord .83191 vs prospective query .45291 indicated calibration support mismatch. This RFC changes acquisition geometry, and separately uses independent local evidence to constrain search. A certificate is a **local empirical check, not a proof of safe generalization**. It does not replace actual role, repeat, ATP and protected mesh gates. No production writes, merge, runtime authority, language or G3 claim.

Fresh owners DEV 2903, HOLD 2909,2917,2927; same declared source fixture hold6 ("scene6 delta gives alpha"); stable two role addresses. Native Flat 3×128 and six physical ticks. Four inherited corner chemistry states; fresh interiors cross29=(.375,.625), high29=(.625,.875). Only initial ATP multiplier 1-.15a and Ado increment .12b change, masked export and owner/source/clock exact. Role references not part of fitting. Phase P=2; equal L2 action .18 (squared input dose .0324, not joules).

## Equal acquisition control and geometry

Use RFC28 shell 384 signed permutations of (1,2,3,5) normalized to L2 .18. Maximin layout is the old 24 anchor coordinates. Paired layout is its first 12 coarse anchors and 12 distinct microprobes with normalized chord closest to .45 (novelty, then index tie-break), partners assigned to separate held folds, offset +2. Both 4-fold/6-held/18-fit. Each method sees exactly 24 FIT observations; union 36 is physically acquired once but other-only anchors are never in a model. Four fixed priors and identical local residual kernel / OOF rank selection / risk score from RFC28.

Eight shared blind rank panel actions: 4 near (minimize worst nearest-anchor chord across both layouts), 4 far (maximize best nearest-anchor chord), index tie-break. They are excluded from both anchor sets and never used to fit, score, certify or choose. Report concordance independently on near and far, and pool within-stratum pairs only. A second, separate panel: eight coordinate-only greedy set-cover certificate probes at fixed normalized L1 radius .35, maximizing incremental geometric coverage, index tie-break. Certificate probes selected after excluding both anchor sets and blind panels. Remaining shared inverse candidate pool 332 novel programs. Before outcomes, geometric coverage is 88/332 (26.51%); preregistered quota >=25%. This layout does not guarantee quality; minimum qualified coverage >=10% pooled and in at least half the held contexts. Coordinate-only OOF/query median gap is .3790 maximin vs .05346 paired; query max chord increases .7511 to .8771. This is a trade-off, not native evidence.

## Frozen protocol / four equal-probe modes

All model predictions and fit receipts fixed before certificate probes; certificate measurements precede role reference. Define Q_c = candidates with at least one independently qualified certificate observation within normalized L1 .35. Qualification unchanged: effect RMS >=.001; relative forecast error <=.5. Certificate outcomes may only change Q_c, never the fit, calibrated variant, risk score, or target. Keep RFC28 risk as empirical proxy, radius .80 and cap 1.5*max(.001, OOF q90). Ranking score = predicted absolute RMS error + .5*risk, trust-first. Four variants:

- maximin_rank: maximin fit, unrestricted score, certificate check after choice.
- maximin_covered: same fit/score, select only Q_c ∩ trusted when nonempty.
- paired_rank: paired fit, unrestricted score, certificate check after choice.
- paired_covered: paired fit/score, select only Q_c ∩ trusted when nonempty.

All consume 24 fit +8 cert +8 blind observations per target-state, plus inherited six sparse probes, 2 OFF and 2 reference arms. Compared to RFC28, the 8 blind probes are extra; this is NOT equal total acquisition across RFCs. Union experiment executes 36 fit probes instead of 24. Within each state, all proposals frozen before blind outcomes. Candidate selection uses rounded score then index, target not included in fit. If covered trust region is empty, force only an unrestricted diagnostic and record abstention; otherwise select eligible best and abstain if weak goal or pred rel >.4. Any failed gate sets policy_index=null, not a live action. All proposals executed twice as restored-state **scientific diagnostics**, even abstentions, so all-target error is comparable; permitted-only error separately shown, never substituted for all-target error. Both roles' opposite proposals serve wrong-role control. Each mode receives same physical execution budget and equal dose. Unchanged actual role gate: detectable, permitted, realized rel<=.5, wrong-own>=.15, exact repeat, protected mesh<=.10 and ATP deficit<=.05; distinct reference required for pair gate. No runtime promotion.

4×[4×24 + 2×(2 OFF+6 sparse+36 union anchors+8 cert+8 blind+2 refs+16 inverse/repeats)] = **1008 actual arms / 6048 ticks**. 64 inverse repeats, 24 OFF repeats. All evidence replay from original native tapes. No parameters adjusted after held outcomes.

## Decision criteria, held split only

Keep all modes including failed attempts. Primary combined requires:
1. locality (paired_rank vs maximin_rank): median gap reduction >=50%, blind pooled rank +.05, all and detectable forced physical error noninferiority (gain >=-.05), sufficient detectable/near/far rank targets >= half.
2. covered navigation (paired_covered vs paired_rank): geometric coverage >=25%, qualified coverage >=10% pooled and >=10% in >=half contexts; strictly more prospective permits AND verified role gates; >=2 role gates and >=1 pair gate; all/detectable forced physical error noninferiority (gain >=-.05).
3. overall vs maximin_rank: both preceding criteria, all modes exact repeats and equal dose, all/detectable forced error noninferiority, strictly more role gates, mean ATP deficit <= baseline+.001. Additional ablation paired_covered vs maximin_covered reported with no claim of independent cause if contrasts fail.

All are research-screening criteria, not statistical confidence bounds. Weak targets excluded from detectable denominator; all-target denominator and count retained. Empty permitted set gives null error, not zero. Shadow requires >=2 distinct held roots with both paired_covered context pair gates and identical source addresses; still no runtime authority. Any result, including NO-GO, will be reported. Spec frozen before native CI.
