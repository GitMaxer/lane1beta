# CAM XCIV — deterministic fixed-budget max-min source credit with a fail-closed certificate

## Motivation and scope

XCIII source-pair geometry improved held content pair signs 3/4 vs 2/4 CE and 0/4 inverted-source, but free held pairs 0/4. The actual recorded fit certificate showed that 1013 could not meet margin .15 under exact terminal span protection and radius2, whereas 1019 could. A fixed heuristic mix of onset and pair contrast cannot reliably distribute a scarce update budget; optimize the worst target-vs-all rival margin directly, never suppress EOS in inference.

Follow-up detached analysis on the exact archived XCIII raw SHA 244b49b6fa225525aec7663b000d4b23e8b960826a82b51623ebd8a3efc18e05: seed1013 dual support exclusively EOS (90.15% weight key0 A/B); old witness yields minimum necessary radius2.50029 for margin .15; exact terminal projection removes68.51% first feature energy and51.17% pair-difference energy. Detached unprotected radius2 envelope gives +.58155 fit margin but actual original terminal logits drift1.95086 and EOS margins fall from2.24–2.42 to .198–.482. Seed1019 lower radius1.64889, projection removes62.00% first feature energy and43.59% pair-difference energy; unprotected envelope +1.02550 but one actual original terminal EOS margin flips to −.07035. Do **not** deploy unprotected direction or enlarge radius; [detached envelope and witness support](cam_phase94_xciii_detached_envelope_2026-12-28.json).

Inspired by [Lacoste-Julien/Jaggi pairwise Frank–Wolfe](https://papers.neurips.cc/paper_files/paper/2015/hash/c058f544c737782deacefa532d9add4c-Abstract.html) and [Boyd/Vandenberghe convex duality](https://web.stanford.edu/~boyd/cvxbook/), and XCIII's own archived numerical solver. No claim that this norm objective meets any specific linear-convergence theorem assumptions. Research pin 0a6f800cc98a1e19b1d7e5b0b29d9125ba696099 at entry, main independent a352312. Explicit CPU-only research utility; no routine runtime, decoder, theta, archive or learning hook changed.

## Algorithm and concrete engineering changes

For actual correction-train read vectors x_i, full vocabulary target t_i, every other rival j (including EOS), and terminal feature span basis Q, use P=I−QQᵀ. Let g_(ij)=z_i[t_i]−z_i[j], A_(ij)=Px_i⊗(e_t−e_j). Solve:

  max ||D||_F≤R, QᵀD=0  min_(ij) (g_(ij)+<A_(ij),D>), R=2, target margin .15.

For any valid simplex λ, U = λ·g + R ||ΣλA||_F is an upper bound on the frozen protected fit objective. The explicit rounded candidate along ΣλA gives a measured lower witness L after actual FP32 rounding. Candidate uses R*(1−1e−6) to avoid accidental budget overshoot; independently check actual norm and original terminal drift. No widening radius, no weakening terminal span, no heldout selection. If numerical upper < .15−1e−5 => certified infeasible; if actual rounded witness and native per-row FP32 margin ≥ .15+1e−6 and terminal/budget guard passes => admissible. Already-satisfied or unresolved => no write. Bound conditional on frozen numerical terminal projection, not a proof of outer neural impossibility. Actual native per-row FP32 terminal logits also checked (≤1e−5), separate from float64 mathematical drift. A strictly exact symbolic nullspace is not claimed after FP32 rounding.

Implementation: deterministic pairwise simplex updates, greedy toward minimum gradient and away from maximum supported gradient, bounded derivative bisection/line search, max1024 iterations and explicit gap status. A simplex certificate is valid irrespective of solver convergence. Rank-one Gram computed from feature dot products × class indicator differences, not explicit n×d×v constraints. Bounded n≤256 => Gram ≤524288 B at float64; W≤1M entries. No SciPy dependency in implementation. Independent previous optional SciPy solver serves only as oracle. Even if iteration budget expires, no write without actual feasible certificate. Unit test reproduces unresolved_no_write on a prior feasible problem with max_iterations=1.

Owner transaction: strict disposable exact idle anchor and runtime source, same source bank hash, no active learning/evaluation/decoder axis, bounded CPU FP32 SGD W. On admissible rounded witness, one atomic W-only write; verify full exported owner excluding **only** W and exact native clock/learning counter/bank; rollback W on failure. Infeasible/unresolved/already-satisfied never writes; actual before/after W hashes match. This is a local readout correction from observed native features, not a native learn_batch event or live physics update.

## Archived XCIII oracle (no native run / no W installation)

Final implementation on exact pinned XCIII fit rows reproduced prior independent SciPy dual upper bounds. Seed1013 certified infeasible U−.4777900025, L−.4777926727, native FP32 L−.4777930975; seed1019 certified feasible U+.4232586563, L+.4232559065, native FP32 L+.4232560396. Gaps 2.67e−6 and2.75e−6; 128 and134 pairwise iterations. Native FP32 terminal max drift1.43e−6/7.15e−7. [Archived oracle and actual simplex weights](cam_phase94_xciii_archived_oracle_2026-12-28.json). This verifies optimization arithmetic; no old archived data used to choose fresh arms.

## Native fit/holdout protocol

Reuse XCIII four acquired keys, 16 actual terminal stores and same query/validity metadata; first two keys only correction-fit, last two correction-held (not withheld from initial native acquisition). Exact four real repeated query presentations and authenticated scope. Fit only complete training A/B pairs with two positive source-bound eventful first native rows; terminal true-prefix actual teacher trace captured separately. No fit => no correction or candidate solver on synthetic data. Shared ordinary acquisition snapshot, CE/EOS/source_pair/inverted-source controls identical to XCIII, same rounded norm2. Max-min fixes radius and strict target margin; no substitute seed, no threshold change after pilot.

If the source pair/terminal admission itself fails, only actual ordinary baseline. If source-admitted but max-min certificate fails, compare other research controls independently while max-min W/clock unchanged, reference actual ordinary result in intent-to-treat policy metrics **without duplicating a native rollout**. Report separately actual max-min writes and matched controls on feasible cohort (conditional, not all-seed improvement), all source-admitted controls and all-seed intent-to-treat.

Exploratory pilot1021 used source package 45aa870dc084c6962e557975b7fba06b8b0bbd6e08df3b6d82430b4eee976270, before adding stricter native FP32 arithmetic guard. Pilot only: 2 train source rows/2 terminal witnesses, U+.61842497/L+.61842234. Max-min actual train2/4 and held2/4 complete exact+EOS, held both-correct1/2 vs0/2 other controls; pilot not a generalization result. Explicit hardening added native FP32 lower and terminal check irrespective of pilot score. Final locked fresh 1031/1033/1039 package 06a35471f3062037497b1177711d66cf0feb2ba24114064677ea5ebb13bd42dd. [Exploratory pilot raw](cam_phase94_maxmin_pilot_2026-12-28.json.gz), [independent audit](cam_phase94_maxmin_pilot_audit_2026-12-28.json), [exploratory solver](cam_phase94_exploratory_solver_2026-12-28.py).

## Fresh locked outcomes

All 3 locked fresh owners source-admitted and **certified feasible**, no replacements; fit rows2/4/2, terminal witnesses2/4/2. 48 actual terminal records, 288 physical acquisition ticks. 288 actual free evaluation rollouts (6 arms × 16 cases × 3 seeds), plus 12 fit free rollouts =300 total. 3688 measured evaluation/presentation/conditional physical ticks (3520 evaluation,168 fit; exact rollback means tick IDs can be reused in distinct real forks). No policy reference duplication in this cohort, because all three max-min certificates authorized actual one-shot W writes. Actual held known source-positive12/12 for all arms, train10/12, all nonknown positive scoped source0/12 in each split per arm.

| Seed | Fit first / terminal rows | Iterations | Lower (native FP32) | Upper (FP64) | Numerical gap | Actual rounded norm | Terminal FP32 drift | Necessary R at .15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1031 | 2/2 | 113 | 0.704290 | 0.704293 | 2.12e-06 | 1.999998005 | 1.19e-06 | 1.0218 |
| 1033 | 4/4 | 310 | 0.198198 | 0.198200 | 2.79e-06 | 1.999997999 | 1.43e-06 | 1.9063 |
| 1039 | 2/2 | 149 | 0.699988 | 0.699990 | 2.67e-06 | 1.999998000 | 4.77e-07 | 1.0875 |

Independent audit reconstructed every candidate and checked exact W hashes and non-W owner state. Norm controls have radius2 up to FP32 rounding; maxmin norm1.999998 due conservative FP32 guard. This is a fixed fit certificate, not a heldout or biological guarantee. All three native_fp32 fit lower >.15 strictly. Relative budget margin and terminal protection remain unchanged.

| Arm / split | Free exact+EOS /12 | Both free /6 | Best content (offline) /12 | Both target signs /6 | Terminal EOS /12 | Nonknown nonempty /12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ordinary/train | 0 | 0 | 3 | 0 | 12 | 0 |
| ordinary/held | 0 | 0 | 2 | 0 | 12 | 0 |
| ce/train | 4 | 1 | 4 | 1 | 12 | 12 |
| ce/held | 4 | 1 | 4 | 1 | 12 | 12 |
| eos/train | 3 | 0 | 3 | 0 | 12 | 12 |
| eos/held | 3 | 0 | 3 | 0 | 12 | 12 |
| source_pair/train | 6 | 3 | 7 | 3 | 12 | 6 |
| source_pair/held | 4 | 1 | 6 | 3 | 12 | 2 |
| shuffled_pair/train | 0 | 0 | 0 | 0 | 12 | 12 |
| shuffled_pair/held | 1 | 0 | 1 | 0 | 12 | 10 |
| maxmin/train | 8 | 4 | 8 | 4 | 12 | 8 |
| maxmin/held | 6 | 2 | 8 | 4 | 12 | 2 |

On correction-held keys **6/12 complete actual free responses, 2/6 actual both-correct opposite pairs** vs ordinary0/12 &0/6, CE4/12 &1/6, EOS3/12 &0/6, heuristic source_pair4/12 &1/6. Per-seed held correct maxmin2/4,3/4,1/4; CE2,1,1; source_pair1,2,1. The gain is bounded (three seeds, two held keys each, shared content vocabulary, keys were acquired natively before correction). On recorded fit and observed train cohort, actual maxima 8/12 free correct, both4/6, vs source_pair6/12 and3/6. No true abstention claim: despite zero nonknown positive scoped votes, maxmin still generated nonempty content on 2/12 held nonknown and8/12 train nonknown; CE/EOS yielded nonempty12/12 each. All legitimate held and train conditional terminal EOS events correctly selected in all arms (12/12 per split); this is actual teacher-conditioned terminal, not a guarantee of free trajectory completion. Mean held target vs EOS −0.52344, target vs other content −0.22109 for maxmin, actual signs4/6, top content8/12. Primary success remains small native free response, not surrogate score.

[Fresh raw](cam_phase94_maxmin_fresh_2026-12-28.json.gz), [independent audit](cam_phase94_maxmin_fresh_audit_2026-12-28.json). Fresh raw SHA256 10b179fe8a260009066ef841f650f5c05ed7ca37ec2e044e227c23d109e2a97f. No heldout row in the solver (source-conditioned fit bank hash and actual native logit/feature attestations checked). Numeric solutions converge tightly on three admitted owners. Archived 1013 and forced one-iteration budget on 1019 test fail-closed arithmetic. In addition, two **actual re-acquired native adverse banks** were run after the locked fresh panel: 1013 reproduced exact earlier fit bank SHA, certified infeasible (U−.477790, native FP32 L−.477793); 1033 reproduced its exact fresh fit bank SHA, with iterations=1 U+2.02656 and L−1.31198, unresolved. Both are actual no-write owner invocations: identical before/after W hash, complete exact owner unchanged, 0 atomic writes and 0 correction ticks. Separate two acquisitions (32 actual stores,192 physical learning ticks plus fit captures), not counted in fresh 300 rollouts. [Actual native adverse no-write receipts](cam_phase94_native_no_write_2026-12-28.json); reproduce using tools.probes.cam_certified_maxmin_no_write_probe. No fake live treatment or candidate install.


## Decision

**Advance as a bounded opt-in candidate, not a default policy or main merge.** The certificate changes the outcome beyond fixed heuristic credit on this declared fixture, and fresh individual/paired free improvements survived real source, equal norm controls and terminal protection. The outstanding barriers are still source truth to arbitrary content, real abstention on missing/conflicting knowledge, independent family/label coverage and scaled native representation. Next priority is a locked independent larger 4×256 native cohort with the same radius and EOS constraints, matched independent source-admission/clock controls, adverse and nonadmitted seeds retained, explicit paired free correctness, terminal retention and genuine abstention/no nonknown fabricated answers. If transfer fails or fit is infeasible, diagnose source/onset-vs-terminal feature overlap using the detached envelope, never relax terminal protection or inflate radius by default. Requalify separately on exact current main only after review; no G3/CUDA/production claim.

## Reproduction and tests

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m tools.probes.cam_certified_maxmin_credit_probe --seeds 1031 1033 1039 --out /tmp/xc94.json

python -m tools.probes.cam_certified_maxmin_credit_audit /tmp/xc94.json --out /tmp/xc94-audit.json

Independent NumPy reconstruction of projected rows, simplex support, full-space weighted direction, conditional upper bound and rounded candidate, actual native FP32 arithmetic cross-check, norm, terminal guard, W hash, fail-closed no-write receipt, genuine physical first and terminal trajectories. Reuses XCIII independent audit for every control; verifies same source fit bank and no heldout contamination. Report exact matching subsets, neither add repeated test counts nor count a referenced baseline as a new physical case.

Full existing branch CPU workflow selection plus CAM tests: **3430 passed, 8 skipped, 15 subtests** (430.30 s). Separate NightLab glob selection: **1006 passed** (87.26 s). Final focused three tests independently passed including archived old/fresh oracle, iteration exhaustion, corrupt simplex rejection and actual adverse owner receipt (3 passed, not additive); Python compilation passed. The full CPU selection used the initial versions of those same tests; later archive assertions were revalidated in focused gate. Exact final source package 06a35471f3062037497b1177711d66cf0feb2ba24114064677ea5ebb13bd42dd, actual fresh raw hash verified. New GitHub CI requested by publication. No main modifications.

G3_tested=false; release_permitted=false.
