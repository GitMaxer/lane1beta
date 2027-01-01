# Purple P49 — HD/VSA four-cell contrast, detached diagnostic

**Scope:** no runtime/default/learning changes and no new native run. Reanalyze archival physical G11 results pinned to common `4b3c39f0d51390fadbec9e7b0521d6777ab43c61`. Purple P47 baseline `69a2b1a90c83e98840a9f255ed43c7bb7a7ae146`. No direct control over generated responses.

## Formal distinction

For a fixed, lawful role × filler design with exactly four distinct sources ordered 00,01,10,11, let columns of X be actual same-seam feature vectors. The signed interaction is Xc, c=(+1,-1,-1,+1). Additive representations x_ij=a_i+b_j have Xc=0 even when every pair differs. For a fixed affine margin w·x+b between the **same two** rivals with checkerboard truth labels c or -c, the signed sum of margins is ≤||w||·||Xc||; when Xc vanishes, strictly positive margins in all four cells are impossible. This is conditional on a common affine read; it is not a universal bound on nonlinear recurrence, arbitrary labels, or other readouts. Primary derivation is inspired by Smolensky, [TPR section 3.8](https://doi.org/10.1016/0004-3702(90)90007-M). 

The gate demands exactly four distinct sources, common group, complete grid with same rival pair, eventful actual seam vectors and eligible checkerboard expected labels. An actual affine certificate requires supplied weights and observed score differences reproduced within explicit numerical tolerance. A numerical near-zero is not exact annihilation; absent read/event is unassessed. The caller must certify role/filler semantics independently, not derive role labels from outputs. Pairwise distances alone cannot establish separability. 

## Native archive result

G11 is **not** a role×filler checkerboard task: frozen prompts ask for the same role (color) across two templates and two visible fillers (tan/red); signs (+,-,+,-) follow filler, not checkerboard. Assessing the native rectangle as nuisance interaction is valid; applying the checkerboard theorem to its responses would be mathematically false. All three raw manifests, compressed parts and complete streams were checked; first score arrays decoded and SHA/size/finite/argmax verified. Source joins use raw prompt SHA + prompt IDs, first read/score join is by same panel and explicit first position/empty prefix, not cross-format feature hash equality. Native source and CA3 vectors are available before first response; eventless first physical read is unassessed; native read and full-score raw bytes are separately checked. No inferred missing event.

| Seed | Arm family | Raw-query distinct pairs /6 | CA3 distinct pairs /6 | Read distinct pairs /6 | Read interaction norm | Correct positive tan/red margin /4 |
|---|---|---:|---:|---:|---:|---:|
|4013|stock/key/sham (each)|6|4|4|0|2|
|4013|source|6|6|6|0.617594|4|
|4019|stock/key/sham (each)|6|4|4|0|2|
|4019|source|6|6|6|0.777062|4|
|4027|stock|6|0|unassessed|unassessed|unassessed|
|4027|key/sham (each)|6|0|0|0|2|
|4027|source|6|4|4|0|4|

48 seam rectangles across 12 arm×seed groups; 46 measured and two first-output seam rectangles unassessed. Source-specific actual CA3 interaction norms ~0.0080184, 0.0556522, 0 across three seeds. In controls every raw-query rectangle has six distinct pairs, collapsing at native CA3 and remaining degenerate downstream. This observational contrast is not a fresh causal isolation of CA3, route or W. Seed4027 source shows **zero interaction yet all four signed filler margins correct**; maximizing interaction or rank would reward the wrong property here. G11 labels are engineering-supplied visible grammar. These margins are only rival comparison; full vocabulary, exact trajectory/EOS and independent hidden acquisition/retention remain mandatory.

## Research transfer and next test

Rigotti et al. [Nature 2013](https://doi.org/10.1038/nature12160), Fig.5: nonlinear mixed selectivity/shattering dimensionality can collapse on errors even while individual cue identity remains decodable. Bernardi et al. [Cell 2020](https://doi.org/10.1016/j.cell.2020.09.031), Figs.2–3,6: held-condition CCGP and high shattering may coexist; context generalization declines on errors more clearly than conventional decoding. These biological observations motivate simultaneous measurement of interaction and held-condition transfer, not proof Lane biology.

Next true checkerboard protocol: preregister true two roles × two fillers with *the identical rival pair* and crossed expected labels, same authenticated native owner/state/routing policy. Include ordinary nuisance rectangle (negative control), real eventfulness, actual source→CA3→presented/read→score, paired owner and no target input. Probe on wholly held conditions, not random trial split or fitting held vectors. No forced target/logit/promotion. If interaction vanishes before read and fixed affine W certificate is genuine, prioritize localized representation factorization; if interaction survives but readout fails, localize credit; if missing event, report availability separately. Repeat independent owners, require old exact retention and novel exact acquisition+learned EOS plus unknown-negative controls. No widening D by default.

## Reproduce

From this directory, using a local git checkout/object store with the pinned common commit. 
```sh
python -B -m unittest -v test_contrast
python -B fetch_g11.py /path/to/checkout /tmp/g11-archive
python -B audit_g11_rectangles.py /tmp/g11-archive --out RESULTS.replay.json
cmp RESULTS.json RESULTS.replay.json
```
Original G11 source: [PREREG](https://github.com/GitMaxer/lane1beta/blob/4b3c39f0d51390fadbec9e7b0521d6777ab43c61/experiments/knowledge_core_unification/blue_g11/PREREG.md). This adapter consumes only immutable public native receipts. Seven unit tests include exact additive distinct, true interaction, nuisance refusal, eventless, cross-owner, wrong affine, duplicate source. No scientific threshold optimization was performed. 
