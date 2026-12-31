# M41 — dimension-aware local refinement spectral gate
Base Wave16 6358798, Orange M35 15df1f0.
M38 fixed replicate spectral ratio2.2 refuses stable raw refinement batches at D256 / n64. Shape-aware isotropic null: deterministic 128 simulated centered Gaussian matrices per (n,D), empirical .99 upper ratio of largest covariance eigenvalue vs median remaining nonzero, retain old floor2.2. No hidden target, no held tuning, no distribution-free confidence guarantee; anisotropic structured noise may still refuse. Only explicit experimental spectral mode; same CAL improvement, same-effect and rival gates, complete dependent alias requalification, atomic rollback.

12 fresh seed41101/41109/41121/41131/41141/41151×256/512D panels; same hetero noise and close .97/.88 axes; 448 extra observed sensor pairs per attempted 2-chart budget. Risk-active selection independent of oracle; compare fixed same selection, random, noise oracle, size-aware active. D256 n64 empirical threshold2.573477, n32 floor2.2, D512 both floor2.2. Same held 144 per panel.
|policy|correct/wrong/refusal of1728|mean error|max error|accepted chart refinements|
|---|---:|---:|---:|---:|
|baseline|1529/199/0|.08553|.33292|–|
|active fixed|1616/112/0|.07229|.27362|12/24|
|random fixed|1560/168/0|.08002|.33378|9/24|
|noise oracle fixed|1616/112/0|.07229|.27362|12/24|
|active size-aware|1712/16/0|.05926|.21051|24/24|

Active size-aware improves baseline12/12, wrong −91.96% vs baseline, −85.7% vs same budget active fixed; **192/192 unrelated alias values+proof exactly retained** (2 charts×4 alias requalification changes eight per panel). Mixed raw close-effect negative0/12 falsely accepted fixed and size-aware; rollback exact12/12. No claim for multiple mixtures/anisotropic sources or real-world data. Strong synthetic controlled result supports shape-dependent calibration rather than general fixed threshold. No production activation; next real sensor source validation and more adversarial mixtures.

Current full Orange regression **51/51 PASS**. JSON M41_SPECTRAL_REFINEMENT_RESULTS.json; run benchmark_spectral_refinement --assets --out.
