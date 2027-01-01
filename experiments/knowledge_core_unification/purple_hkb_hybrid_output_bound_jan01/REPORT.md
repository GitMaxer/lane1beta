# W31 — Actual measured finite-output dual bound complements rank incidence

## Proof and scope
For each category, actual measured fit equations are `A β≈y` with declared ε=5e-8, candidate β₀, and `e=ε+|Aβ₀−y|`. For any feasible β and any dual weights w,

`|d·(β−β₀)| ≤ |w|·e + ||d−Aᵀw|| · ||e||₂/σ_min(A|scope)`.

The second term is valid because actual fit spans the entire algebraically defined allowed rowspace (full rank or exact categorical structural upper with validated numerical rank and span; ambiguous condition<1e-4 refuses). Null directions outside exact allowed scope cannot change outputs. Both actual fit and independent selection-cal rowspace must be complete for categories needing this direct proof; independent guard has full same category span and phase×category joint support. The dual reconstructs every allowed output from measured rows; checked residual and explicit IEEE arithmetic slack charged, no solver status or latent parameter assumption substituted. The separately tested L1 LP uses actual measured rows only, objective weighted by residual envelope, fixed bounded time/iterations, fallback valid pseudoinverse. LP attempts only outputs where pseudoinverse does not meet EPS=1e-6; verify actual reconstruction before accepting a tighter bound. This is a numerical proof under declared noise envelope and pinned source, not a formal interval arithmetic theorem or a universal true rank claim.

The existing W28/W29 incidence derivation supplies per-output bounds conditional on a postulated rank-family. The new proof uses the minimum valid bound for each output; categories needing direct proof are explicitly marked (4-bit mask in packed record), with independent cal/guard full rowspace required. A direct-only mask establishes finite-output validity for all feasible unrestricted category coefficients, not globally unique rank. Even when a latent rank geometry is non-identifiable, a direct finite-output proof is sufficient for its compact numerical operator. No hypothetical acquisition values used. Exact source/target/guard current pins and proof class/optimization mode bound in certificate. Trusted in-process issuance only, not public signature. Unrestricted16 control fits independent category β using same observed rows and same epsilon, actual dual proof, no low-rank assumption. Old W26 typed/unrestricted controls keep their own prior admission semantics.

## Matched actual results
Eight measured source sets (three exposed/same-source replays, five fresh); 132096 source-prior receipts across measured runs, target/guard source counts in each record. Two measured replays independently reproduce W30 selected coordinates and actual author receipts (+240 source receipts). All target selection/cal/guard data fixed across arms; held output recovered only after admission. Each world also evaluated unchanged exterior HKB hypotheses and refusals.

| Source set | Incidence only | Hybrid pinv/LP | Direct unrestricted16 pinv/LP | W26 typed | W26 unrestricted |
|---|---:|---:|---:|---:|---:|
| Exposed299700 natural plane dense |0/26|26/26|26/26|26/26|26/26|
| Exposed299700 actual W30 acquisition replay |0/26|26/26|26/26|26/26|26/26|
| Fresh300700 natural plane |0/18|18/18|18/18|18/18|18/18|
| Fresh301000 natural plane |0/34|34/34|34/34|34/34|34/34|
| Fresh300800 natural line |0/26|26/26|26/26|0/26|26/26|
| Exposed300500 sparse W30 rank-assisted acquisition |22/22|22/22|0/22|0/22|0/22|
| Fresh301100 sparse natural line |0/24|0/24|0/24|0/24|0/24|
| Fresh300900 nonstationary |0/23|0/23|0/23|0/23|0/23|

**130 newly issued actual near-exact finite-output hypotheses where global incidence alone refused; 22 previously issued rank-assisted hypotheses preserved using incidence-only proof.** All direct16 controls also qualify those 130 with same threshold and data, so not unique rank or predictive advantage. Dense plane exposed bound 3.106e-6→1.207e-7; additional actual acquisition replay1.734e-6→9.275e-8; fresh plane bounds1.222e-7 and1.195e-7, natural line1.663e-7. Direct16 bounds comparable. All five new-positive source sets require direct mask15 (all categories), demonstrating actual finite output proof rather than global latent rank identification. Rank1 prior assisted sparse22 preserved mask0 despite direct rowspace failure, demonstrating complementary proof classes. Model3996B line /4028B plane vs4044B direct16, no total source authority compression (roughly248–253MB/source world). LP never necessary in measured natural positive data, so no claimed natural LP increment. Exposed same-source replay counts not independent biological evidence.

Six actual independent guard red receipt revocations invalidate issued old handles; revision1 reissues exact whole categorical and held answers, old stale. Fresh301000 additionally actual unrelated B prior conflict leaves adapter exact identity/record/current, dependent A conflict invalidates only actual dependents, actual source conflict deletion and explicit new issued prior requalify exact categorical outputs; unchanged sibling identities preserved. Nonstationary and sparse negative refuse; no extrapolation by a missing direct rowspace. No native Ziwago free answer, no production/default changes.

## LP challenge and mathematical tests
Analytic test intentionally uneven measured matrix gives pseudoinverse bound >EPS, checked L1 dual bound <EPS for same actual fit and candidate (128 independent feasible perturbations within bound); observed residual charged; exact rank2 scope passes and omitted/ambiguous span refuses; independent guard mismatches and category holes refuse. Two fresh *metadata-only* stress searches (301200 controlled precise author intended, 301300 natural intended), ≤750 candidate subsets at first category, seek nominal L1-vs-L2 challenge before source responses. Neither found the predeclared challenge (718/725 robust trials); no new source acquisition or selected-label cherry-picking. Those stress outcomes are not measured held cohorts. `verify.py` confirms eight measured + two transparent bounded-search records. All records plain JSON.
