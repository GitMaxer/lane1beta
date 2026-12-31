# M27–M28 — selective numerical cue и расширяемые близкие оси
Base Wave16 6358798, Orange M26 5032f41.
## M27: support floor and two equal-budget views
M24 OOD false admissions: open numerical similarity does not prove identity. Proposal: retain negative CAL gate; also threshold at admitted positive CAL minimum minus .02. Alternative representation: 32D projection of stock positional MAP + 32D numeric endpoint/observed span length binding, both from same actual native BPE source. Compare equal-dimensional duplicate positional block control and original map64. No hidden target read or token IDs; action span still independently supplied. Not two independent factual sources. Empirical gate only (4 CAL per known phrase; no conformal guarantee).
Motivation: [recursive sequence binding](https://arxiv.org/abs/2201.11691), [real-valued sequence binding](https://arxiv.org/abs/2608.28334), [OOD calibration variability](https://proceedings.mlr.press/v329/novello26a.html).
18 matched fresh panels seed27101/27109/27121 ×256/512D ×name nuisance 0/.25/.70; same 64D budget and source groups. Held OOD phrases independent from CAL, new shared-token extensions. Each context level: 576 known,408 OOD,288 triple composition.
|context|map negative known/OOD/comp|map support known/OOD/comp|split negative known/OOD/comp|split support known/OOD/comp|
|---|---:|---:|---:|---:|
|0|576/80/288|576/0/288|576/32/288|576/0/288|
|.25|576/53/288|576/0/288|576/30/288|576/0/288|
|.70|434/0/127|403/0/98|492/9/174|454/6/144|
All known accepted routes and accepted compositions exact; other cases refuse. Duplicate map split negative 80/51/0 OOD, support 0/0/0, known576/576/401, comp288/288/100. **Support floor strong in low/mid controlled nuisance; no extra capacity needed; split representation trades increased high-nuisance coverage against 6 false OOD.** No universal semantic/OOD claim, no default activation. Source-qualified M unchanged, refreshed theta retains old geometry. Unit test1/1 incl forged gates and trusted generation.
## M28: incremental orthogonal residual owner
M22 refuses new axes if close to old direction; M23 learns a shared low-rank basis but rotates older coefficients. Instead project fresh, unlabeled raw intervention observations onto complement of frozen basis twice. SVD residual rank by lower-tail noise edge, independent CAL verifies new residual energy. Never rotate existing atoms; each alias stores sparse significant projection coefficients with separate lexical source receipts. Numerical terms immutable. Each residual atom depends conservatively on **all active prior atoms used in projection**, so early source revocation may invalidate subsequent atoms, not just immediate aliases. Nothing new is asserted from a revoked dependency.
36 matched fresh panels seed28101/28109/28121 ×256/512D ×noise .03/.12/.30 ×close cosine .88/.97. Six acquisition batches (each one simulator intervention family, not provided as axis labels), prior first3 directions then close two new and independent one. 16 FIT +8 CAL geometry per batch, 8+8 alias observations. Same input M22/Residual, 120 held combinations.
|noise/cos|M22 correct/wrong/refusal|residual correct/wrong/refusal|flat same residual gate correct|
|---|---:|---:|---:|
|.03/.88|252/0/468|720/0/0|720|
|.03/.97|252/0/468|720/0/0|720|
|.12/.88|252/0/468|720/0/0|720|
|.12/.97|252/0/468|720/0/0|720|
|.30/.88|166/86/468|650/70/0|144|
|.30/.97|166/86/468|649/71/0|144|
Residual rank6 all36 panels vs M22 rank4; 288/288 close-new single alias effects within tolerance .15 (M22 0). Exact held prior predictions+source pins after growth432/432; after one alias correction 828/828 other qualified predictions,36/36 corrected; late geometry revocation 144/144 dependent refuses,720/720 others exact. **Early revoke invalidates all24 aliases/panel** (864 total), due to dependency closure; next M30 investigates independent raw local chart w/o rotating old basis or broad parent lineage. High-noise errors persist (141/1440); no default. Unit test1/1 tests exact close-axis birth, protected revision, stale/forged guard. No real full Flat or language generalization.
Results M27_SUPPORT_RESULTS.json, M28_RESIDUAL_RESULTS.json; run benchmark_cue_support and benchmark_orthogonal_revision --assets --out.
