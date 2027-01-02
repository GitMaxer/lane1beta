# AGN-7B — Stochastic Receptivity-Conditioned Causal Geometric Plasticity

Continuation of [AGN-7A](../agn7_stochastic_geometric_plasticity/REPORT_RU.md), exact base `93d3be9d1996191c661b5a30fd88205624c6dba2`, native tree `9358e3951e07ea2ecfe53f6776d7373780f39ed5`. All work external research opt-in; no native, HKB, SLL/decoder, ASAP, phase protection or MESH modifications.

## AGN-7A — completed physical results

[CI 53241309595](https://github.com/GitMaxer/lane1beta/actions/runs/53241309595): **2/2 SUCCESS, 1776 actual integrated stochastic CPU ticks**. Both complete ZIP artifacts verified by SHA256, then independently rerun the previous `verify_campaign.py` on their complete scalar receipts. Aggregate copied as `AGN7A_VERIFIED.json`; no raw traces or checkpoint. All 1552/1552 common same-source random/mask comparisons, 1264/1264 matched-angle slots, 416/416 admitted endpoint zone slots; 984/984 matched role-noise slots. 96 matched flat/typed physical doses. Every fork and whole panel rollback. Six identical-input common-field replays exactly equal, six alternative random field draws also happened not to switch any physical spike on these selected six states; do not claim independent noise itself impaired these outcomes.

| Actual held /24 role swaps | Distinct physical spike pattern | Equal-count distinct | Unconditional signed spike cosine (12 context groups) | Unconditional MESH cosine |
|---|---:|---:|---:|---:|
| Stock | 0 | 0 | 0 | 0 |
| Flat | 2 | 0 | .0833 | .0827 |
| Typed | 3 | 0 | .0833 | .0827 |
| Full rotation | 9 | 1 | .1116 | .0278 |
| Role-only | 8 | 1 | .2795 | .1458 |
| Dual | 9 | 3 | .2710 | .2594 |
| Wrong lanes | 9 | 2 | .0340 | -.0163 |
| Random direction | 1 | 1 | 0 | 0 |

All novel MESH and spike-alignment gains concentrated in seed19307 (8×128); seed19301 (4×64) had no nonzero two-context signed alignment. Dual had 8/12 physically distinct pairs on seed19307 incl3 count-neutral, conditional cosine .813 on 4/6 context groups, MESH unconditional .519. Context retained 492/497 existing typed signed context bits (five lost), not ideal. Mean ATP drop identical in each seed and no energy advantage. **No acquired gains:** all 4 A/B training elections produced no nonzero update (plus/minus identical score on both owners), so independent held afterA/afterB and permutation equal fixed dual. Old A 24/24 real spike/MESH exact but no learning occurred; 7/12 old source swaps distinct at that evaluation. This is a geometry-to-physical partial signal, not language learning or robust continual acquisition. No promotion to defaults.

## AGN-7B — remedy the sparse causal eligibility

AGN-7A's proposals did not create an observable gain-dependent physical reward even at fully admitted angles. The issue is not lack of mathematical rotation; it may be that the actual trajectory is too far from natural threshold. Rather than increase conductance, force spikes or select using the realized future OU draw:

1. Reconstruct the native exact-step **zero-innovation** reference from the existing AGN-4 deterministic comparator and the actual current pre-tree column state. Snapshot previous somatic OU state (including previous noise only), native NE, sigma and tau, current actual background conductance, passive/metabolic currents, refractoriness. Reject unsupported delivery/role-basal paths explicitly.
2. Mean predicted margin = deterministic zero-noise reference plus gamma × retained previous OU; sd = gamma × native chemical-modulated innovation scale. Gamma=(1−q_s)/G_total. Local expected reach = rho × sin(.60) × |d margin/d g_tree|. Bound receptor priority in [.1,1] with Gaussian-like distance to current expected threshold broadened by variance and reach; prior closed neurons get floor. This is a smooth heuristic, not a calibrated crossing probability or guarantee of monotonicity on all proposals. **Never evaluate or inspect the current future Philox word**. Actual innovation is accessed only after the actual physical tick for a separate comparator equation validation, error cap 2e−4 mV. No forced output.
3. Apply identical receptivity weighting to role/context, wrong-lane and random controls before the same dual-tangent projection. Common physical angle and sum/L2 invariant for all candidates. Coalesce exactly identical mathematical view/gain arms; duplicate physical exposures still performed and counted. Local coalescing prototype on 512 packs: 4608/4608 exact output rows, 1.25× CPU process math ratio (not organism speed).
4. Probe two independent bounded seven-gain directions ±.45 in FIT B, local selection from measured four-endpoint actual spike reward as before, update size still ≤.20 × exposure chemistry. Candidate must improve independent CAL and preserve every observed CAL-context sign and exact protected old A response before acceptance. Held includes fixed unweighted and weighted role/full/dual, wrong/random weighted controls, candidate and equal-norm permutation. Disjoint held identities/phases; zero responses remain in denominator. If the gate rejects, no update.

3/3 additional NumPy contracts PASS; 64/64 random packs reproduce unweighted outputs exactly, including duplicates. New CI planned two fresh stochastic owners 4×64/8×128, **1012 actual ticks each (2024 total)**. At commit time physical predictor accuracy and weighted/plastic superiority **pending**, not yet claimed. Previous AGN7A unaffected. Read outputs via separate artifacts; proceed to adaptive gain learning only if actual physical evidence passes.

Reproduction: follow the AGN7A PYTHONPATH setup, append this folder before AGN7A on PYTHONPATH, run `python -m unittest discover -s "$Q" -p test_receptivity.py -v`, then `python "$Q/native_receptivity.py" --seed 19321 --columns 4 --neurons 64 --output native.json` where Q is this folder. CPU bounded; CUDA optional only when genuinely available.
