# M38 — active source acquisition and atomic precision refinement
Base Wave16 6358798, Orange M36 80918b0 (M35 independent).
M30 learned source-local charts, high noise causes errors especially long composition. M37 independent empirical risk score (paired differences, no universal confidence guarantee) used to choose two uncertain axes. Request additional real before/after sensor observations in controlled simulator; no hidden axis ID in fit, no held answer involved in selection. Proposed raw direction direct, check same-effect closeness, independent CAL improvement and rival margin. Every previously bound dependent alias must pass new independent lexical FIT/CAL against new atom; entire detached transaction rolled back on any failure. Unrelated aliases and receipts unchanged; changed alias UQ discarded, historical inventory retained. No default automatic policy.

12 independent panels seed38101/38109/38121/38131/38141/38151×256/512D, heterogeneous noise .05/.10/.12/.20/.30/.30 permuted, known close pairs .97/.88. 24/24 initially calibrated,6/6 axes. Fixed total attempted additional observations448/panel (2×[64 raw FIT+32 CAL+4 aliases×32 FIT/CAL]); compare risk-selected two charts, random two and noise-oracle two (evaluation comparator only). Same potential new source rows when same axis selected, no use of unselected evidence; 144 held single and unseen compositions up to8 per panel.
|policy|correct/wrong/refusal of1728|mean error|max error|accepted chart refinements|
|---|---:|---:|---:|---:|
|baseline|1550/178/0|.08519|.40554|–|
|risk-active|1624/104/0|.07242|.33800|12/24|
|random|1587/141/0|.07765|.33800|9/24|
|noise-oracle|1624/104/0|.07242|.33800|12/24|

Active selected both .30-noise axes all12 without oracle, same ranking as noise oracle; improves over random mean6/12 (ties/other outcomes retained), improves baseline6/12, wrong −41.6% aggregate. 240/240 unrelated or rolled-back alias predictions+proof exactly retained, calibration records likewise; changed calibration removed. Twelve active failures are geometry spectral instability (fixed ratio2.2 originally chosen for smaller batch); random reasons 12 unstable,3 no improvement,9 qualified. Hypothesis for M41: dimension/sample-size calibrated isotropic spectral null can avoid rejecting stable larger raw batches; require independent mixed negative. No universal statistical guarantee, no native physical or speech claim, not ready default.

Unit1/1 verifies same-effect precision, atomic failed-dependent rollback, incomplete binding group rejection, exact unrelated value+receipt. JSON M38_ACTIVE_REFINEMENT_RESULTS.json; run benchmark_active_refinement --assets --out.
