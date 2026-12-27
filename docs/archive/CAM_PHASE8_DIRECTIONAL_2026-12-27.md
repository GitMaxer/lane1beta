# CAM Phase VIII — directional feasibility and protected frozen-readout triage

**Status: synthetic native scientific diagnostic; no G3, native weight installation, release or production policy.** Phase VII proved a hard CA3 alias on one reused dev family but also found that distinct prompts can produce incorrect EOS margins. Before another native training sweep, separate representational impossibility, learning alignment, and generalization using actual decoder coordinates. The request to review I–VII in main is [issue #21](https://github.com/GitMaxer/lane1beta/issues/21), pinned to Phase VII; this phase is separate.

## Correct geometry: actual SLL input and actual norms

After each actual native read-only distribution, record detached `x = decoder_input(last_features).to(w_projector)` and re-evaluate the *existing* native dot product. The output must match the captured raw full-vocabulary logits exactly (digest and tensor equality). Eventless rows remain unavailable, never fake a margin. Native training and free generation use only the original SLL, not a frozen proposal.

For two observed contextual forks with the same legal answer prefix and opposite next action, let `x_s, x_g` denote the native features at the STOP and GO fork. Let `v = w_EOS - w_cont` for the one canonical legal continuation column, `d = x_s - x_g`. Opposite pairwise margins both at least `m > 0` require

```
x_s · v >= m,        -x_g · v >= m
d · v >= 2m
(||w_EOS|| + ||w_cont||) ||d|| >= 2m
```

The third expression bounds projections with the measured source norms. Exact alias `d=0` rules out opposite strictly positive margins for every shared linear decoder, at any weight scale. A final update `||Delta||_F <= rho` implies

```
d · (v + Delta_EOS - Delta_cont)
    <= d · v + sqrt(2) rho ||d||
```

by Cauchy–Schwarz on the two signed columns. A guarded upper bound below `2m` is a conditional numerical impossibility result. These are pairwise necessary bounds only, not sufficient conditions, not full-vocabulary winners, and not a native speech metric.

**Important source-specific correction:** `ensure_tokens` normalizes columns on vocabulary growth, but online `_update_projector` applies a rank-one additive update (with optional decay/RMS scaling), without unit-sphere retraction. Measured EOS and continuation norms on these fixtures span **1.0551–2.4025** after training. The existing sphere-aware RF-NL minimal intervention intentionally rejects this geometry. Do not normalize these weights for convenience or import its legal unit corridor. Instead use the general linear final-delta relaxation on the actual source.

## Frozen diagnostic, independent of free trajectories

The detached small dense diagnostic in `tools/probes/cam_directional.py` reuses the established RF-NL grouped margin Gram, dual coordinate search, weak-duality lower bound and independent nonnegative support certificate; it does not use the unit-sphere proposal. Require each training fork to be eventful on both prompts; abstain if incomplete. For each desired target column `y`, impose **all** other registered columns `j`:

```
x_i · (Delta_y - Delta_j) >= m - x_i · (w_y - w_j)
minimize ||Delta||_F^2
subject to ||Delta||_F <= rho
optional: ||Q^T Delta||_F <= eps
```

Here `Q` is an orthonormal SVD basis of the actual eventful **training prefix** coordinates before the respective forks, not a basis fitted on dev/fresh data. Protection drift budget `eps=10^-5`. For the constructive search project the Gram directions into the complement of Q, and retain nonnegative dual coefficients. The lower bound on squared minimum final delta norm is `2 a^T deficit - ||G||_F²`; the protected version uses the independently valid `2(a^T deficit - eps||Q^T G||_F) - ||G_perp||_F²`. A float64 candidate is rounded to the source dtype, then independently evaluated for final actual delta norm, protected drift, and every full registered-vocabulary margin. A verified patch gives a numerical upper bound, not a claim that native online learning will reach it. A failed search is inconclusive unless the original, unbuffered constraints have a positive nonnegative support witness above tolerance. No candidate tensor is returned or installed. Source and protected owner are unchanged.

Train only on four pre-existing training families. Keep the two old dev families (exploratory) and four **new** declared family markers `quux,corge,not,inhibit` with new prefix/tail combinations, all in the already registered lexical vocabulary and distinct tokenized prompts from every Phase VI family. No new vocabulary, weight reset or changed training; no fresh data enters fit or protection. These are fresh synthetic combinations, not independent language-domain evaluation. Predeclare margins .05/.15 for geometric sensitivity; train at .05 with radii .5, 2, and 2 + prefix protection; no fit/model selection from fresh results. Separate read-only *native free* generation is measured on all groups with the existing Phase V readiness policy. For conditional localization, use prompt preparation and actual physical prefix advances without motor commit, as in Phase VII, not teacher scores substituted for actual free speech. Exact state rollback at each case and full protected owner verification are mandatory.

## Three-seed results

Seeds 17/31/53, same Phase VI all-legal active matched schedule, two repetitions: 164/158/152 train ticks, 43/43/44 native updates. Native runtime-source SHA256 `a78635da3a2a1cd32126fc23b1763505ba827ddaa9cfa8b048534079b878d14a`, identical to Phase VII because no runtime package file changes. 31 registered columns. All 450 conditional distributions (including prefix advances) were eventful; all 450 recomputed raw full logits exactly. Each of three arms has 30 paired conditional fork opportunities, i.e. 90 pairs / 180 target distributions overall, and 180 independent native free rollouts. Total frontier 2,233 physical ticks, excluding training. Exact state, source, tick and protected learned owner checks passed. [Raw receipts](cam_phase8_directional_2026-12-27.json): `fixtures[].frontier.policies.*.observations`, `.independent_free`, `.fits`. All geometry comparisons below use the identical fully observed pair intersection.

| Transport | Dev alias (of 6) | Dev mean raw L2 | Fresh alias (of 12) | Fresh mean raw L2 | Fresh pairwise impossible at m=.15, rho=.5 (of 12) | Fresh free both eventful / correct (of 12) |
|---|---:|---:|---:|---:|---:|---:|
| Native | 3 | .2460 | 0 | .7358 | 2 | 1 / 0 |
| Residual1 | 0 | .4056 | 0 | .6094 | 3 | 0 / 0 |
| Equal-angle rotated residual1 | 0 | .3685 | 0 | .5883 | 2 | 0 / 0 |

All 12/12 fresh conditional pairs for each mode are not ruled out by the directional bound at margin .05 and radius .5; this is **not** a feasibility proof. Native dev fork-5's three exact aliases rule out any shared decoder regardless of update budget. Residual and angle transport remove them; however on fresh families both residual routes reduce average raw separation relative to native, unlike the collapsed dev example. At margin .15 / radius .5, impossibility counts on dev are 3/6 native, 3/6 residual, 4/6 rotated. At radius 2, the residual/rotated dev cases are no longer ruled out, while exact aliases remain impossible. Thus no uniform residual superiority.

### Full-vocabulary joint fit: training feasibility does not transfer

All constraints: 4 training pairs × 2 rows × 30 competing columns = 240 per seed/arm. Training feature distance is nearly identical for all policies (.56518 native/residual and .56521 rotated on 12/12 pairs); do not infer that the residual was trained to discriminate unseen contexts.

| Final radius / protection | Verified training candidates (of 9 seed×policy arms) | Independent infeasibility certificates | Fresh both pass on verified candidates only |
|---|---:|---:|---:|
| .5, none | 3 | 6 | 0/12 observed pairs |
| 2, none | 9 | 0 | 1/36 observed pairs |
| 2, training-prefix Q | 6 | 3 | 0/24 observed pairs |

No verified candidate solves any dev pair (0/36 observed across successful fits). At radius .5 only seed 31 has a feasible complete training solution; seeds 17 and 53 have numerical certificates in all three policies. For native unprotected, lower bounds/verified or proposed delta norms: seed17 .60186/.60189, seed31 .46873/.46874, seed53 1.31500/1.31501. For protected training, rank Q = 12 each arm; native bounds/proposals increase to 1.14361/1.14366, 1.15080/1.15084, 2.99380/2.99383. At rho 2 the protected seed53 is certified impossible in all policies (native witness gap .79017 > numerical tolerance 1.52e-7). All other training candidate outcomes are verified on the full registered vocabulary after source-dtype rounding, not just EOS versus one foil. No unsupported “all impossible” claim is made for alternative geometry, budgets, candidate search or unseen rows.

Across fresh conditional data, only seed17 native unprotected radius2 candidate passes both margins on one pair; no other candidates do. This weak heldout fit is a stronger negative result than just native training failure: the exact captured features can be linearly fit on training under sufficient budget, but this particular fit does not learn a general contextual direction. A single unsuccessful fit is **not** a proof that no generalizing readout exists. All free arms have 0/12 both-correct fresh pairs and 0/12 both opposite free signs; only 1/12 native fresh pairs reaches both eventful forks, residual and rotated 0/12. Examples native seed17 fresh-0 STOP/GO both output literal `neurons` (target `basal` / `basal integrate`); fresh-2 both output `sensory signals` (target STOP `sensory signals`, GO `sensory signals top-down`). Raw outputs and finish reasons for every free case are in `independent_free.*.rows[].stop_output/go_output/stop_finish/go_finish`.

## Next scientific decision

Do not deploy a frozen patch or spend another large sweep blindly. (1) exact alias cases need representational transport, but transport must be evaluated on fresh families and against equal-angle controls; (2) constrained learning budget is quantitatively limiting on some seeds, especially with prefix preservation; (3) the fresh generalization failure calls for training-family diversity and physically matched training/inference representation, not simply larger final weights. A plausible next stage is preregistered context-aligned native training with counterbalanced cue markers and entirely unused family combinations, matched physical training exposures, a protected-prefix budget comparison, and independent free exact+EOS, old/new retention and continued plasticity. No G3 or production claim.

## Reproduce

```sh
python -m tools.probes.cam_native_phase8 --seeds 17 31 53 --repetitions 2 --out phase8.json
python -m pytest -q tests/test_cam_directional.py
```

This bounded fixture-only executable avoids dense large-vocabulary private G3 operations (maximum 1,024 explicit margin constraints and 1,000,000 projector entries). For a real private source, extend the linear solver to streamed active constraints without assuming fixed unit norms, and perform exact source admission before capture; never use fixture evidence as G3 admission.

Selected CPU gate plus all CAM tests: **3,128 passed, 8 skipped, 15 subtests passed** (244 selected entries, 249.89 s, Torch CPU); 10 new focused tests, 241 total CAM tests. Runtime-package files are byte-unchanged from Phase VII; no new native-default hook. The full three-seed receipt was generated before additional small-tool budget/finite/lower-bound consistency guards were added; the final one-seed bounded CI fixture rechecks the final probe entry point. The core native source identity is unchanged throughout.

Separate NightLab/native-generation seam: **1,007 passed** (86.05 s; not additive as unique tests).
Final-code one-seed smoke completed separately: all three policies' conditional observations and fit receipts exactly matched the earlier one-seed smoke; physical cost and native source hash matched. No default-path or package changes; source anchor contracts and all selected regressions pass.
