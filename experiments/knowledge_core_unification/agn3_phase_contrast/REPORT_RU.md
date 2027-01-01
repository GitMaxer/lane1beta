# AGN-3 — Phase-resolved susceptibility & conserved dendritic contrast

**Base:** `multidimensional` `88d31acb4399c5853813b3d29ae338a1e0d9effd`. Работа на актуальном `ziwago/` tree `429759d639e5603579de767423b84b013635c527`, previously pinned all 260 runtime Python blobs; independently rechecked in this iteration actual dendrite, neuron, column, Flat, integrated driver, trainer_handoff and HMT14 fixture (7/7 exact Git blobs). No HKB, GOA integration, ASAP, multipass MESH, SLL/decoder, native W/default edits, or main changes. Disposable 2×32 actual integrated Flat, standard native `c_m=1`, deterministic HMT14 fixture. CPU Torch 2.16; no qualified receiver or CUDA claim. Colab authorization remains pending the encrypted OAuth file. Ask to Test #22 open, 91 comments, unchanged.

## 1. Phase-resolved native control

AGN-2 examined three cold ticks; this experiment tests ordinary historical state instead of manufacturing a threshold crossing. Each panel advances once through up to 144 **real stock physical ticks**, FIT construction schedule modulo six, fixed before examining held cases. All held role swaps use *exactly the same prestate*, unordered direct sensory cue, clock, active experts, same owner and unchanged W. Nested evaluation wraps the real `life.present_fast`; private native runtime digest `_runtime_digests` checks exact within-evaluation fork rollback (public checkpoint requires quiescence); outer rollback checked using public `_checkpoint`. No physical window increase, predictor, forced spike, adaptive state rewrites or target token access. Each held arm gets one actual native tick. Role IDs are supplied by controlled synthetic HMT source, not autonomously inferred. Existing opt-in `center_basal_drive` ablated separately, **not** matched mean conductance across stock vs centered, but positive physical contact doses matched within each operating point. 12 predetermined phase checkpoints `[0,1,2,3,5,8,13,21,34,55,89,144]`, two fresh seeds 18211/18213, 6 held cases, 4 arms (stock/disabled/flat/typed).

| Metric | Normal tree | Existing centered tree |
|---|---:|---:|
|Actual integrated ticks (including stock history)|864|864|
|Stock total emitted spikes over 144 held calls|966|72|
|Mean actual stock g_tree|7.09880|0.01321|
|Mean normalized stock load|2.88134|0.28390|
|Max paired same-source typed-flat comparator margin change (mV)|0.002018|0.020203|
|Typed-flat matched positive slots|288/288|288/288|
|Same-cue role swaps with different actual spike identities (typed)|0/72|0/72|

288/288 stock-disabled comparisons match observed numeric trace and complete spike masks; no changed emitted spike identities due to typed vs flat in either operating point. No Ca²⁺ plateaus. Centering reduces tonic saturation and increases sensitivity примерно 10× in max measured comparator delta, but also strongly reduces activity (72 vs966), so it is not itself a solution. In standard regime, important comparator states occur after 89–144 physical history ticks, sometimes near threshold; phase availability alone is not sufficient. No selection by held labels or runtime delayed passes.

## 2. Contact-local sign-preserving angular orientation

`contact_orientation.py` implements a bounded geometry-only operator, per branch on the exact active contact support. Let input x, actual local W row w, unit u=x/||x|| and v=w/||w||. Rotate u toward sign(u·v)v by at most 0.35 rad along the tangent, preserve source sign, support and L2 per branch. Random sham uses same angle in a tangent direction orthogonal to u and the actual W gradient, so same norm/contacts and strictly controlled direction; abstain if fewer than 3 contacts or undefined local geometry. Both orient and sham use exact same native BranchAdapter, dose cap and one physical tick. No W writes. 2 fresh seeds 18233/18251, ordinary and centered trees, fixed phases `[0,5,21,55,89,144]`, 1296 real ticks including histories. 

| Mean actual raw branch correction L2, from native adapter pre-cascade projection | Typed | Aligned | Angle sham |
|---|---:|---:|---:|
|Normal|.0127274|.0193799|.0120191|
|Centered|.0101403|.0154426|.0095761|

About 52% stronger raw projection than typed, 61% stronger than matched-angle sham, with matched positive actual dose (144/144 slots per comparison and operating point). But **0/72 role-pair spike distinctions** across both points. Max aligned-vs-typed comparator perturbation .000877 / .009773 mV. Efficacy at first linear projection does not suffice for native event conversion. No promotion.

## 3. Conserved dendritic contrast (new causal mechanism)

`conserved_readout.py` is an isolated opt-in subclass of the existing native BranchAdapter. The real DendriticTree executes exactly once and its actual raw contact delivery and physiological state are retained. The candidate uses only Δr (actual local seven branch projections attributable to typed source correction) and the existing per-neuron branch affinity α to form a local neuron direction d=α·Δr. It does NOT see targets, pre-latch margins, or future spikes. Instead of raising tonic excitation, rotate the zero-mean part of the actual output g_tree on its centered sphere toward the centered d. For g=μ1+x and ||x||=ρ, u=x/ρ, d̂=(d−mean(d))/||d−mean(d)||, t=normalize(d̂−(u·d̂)u):

```
g' = μ 1 + ρ (cos θ u + sin θ t), θ ≤ .35
```

Control rotates by the **same θ** along a reproducible random tangent orthogonal to both u and t. Both directions preserve sum(g), sum(g²), no contact changes, equal L2 distance from native g, and shared admission (both must remain within native [0,8], otherwise both abstain; no clipping or forced events). The actual returned tensor enters the unchanged column AMPA/chemistry/neuron chain exactly once. Native dendrite state remains authoritative; typed pre-redistribution g_tree receipt is separately captured. This reallocates existing *conductance contrast* across neurons; it is not an increase of total tree current and not a claim of equal hardware joules or exact combined soma-input L2 (other inputs and their cross terms remain native). Source-conditioned redistribution uses additional local calculation, not yet performance qualified. Code is external research scope, no default wiring.

### Normal operation, 6 fresh owners

Seeds 18261/18263/18269/18283/18287/18301, same fixed 6 phases, 216 held calls per arm. 1728 real integrated ticks including 864 common history ticks. 432/432 same-state actual contact doses matched; all 216/216 within-pair role slots matched. All 432 redistribution+sham lanes admitted, actual conductance receipt equals real column `g_tree`. Max abs sum error 2.3842e-6 (FP32 cast), L2 error 4.3008e-7, same-angle actual deviation L2 difference 6.686e-7. Equal phase histories/clock, native W and exact rollback. No plateaus.

| Arm | Total physical held spikes | Same-cue role swaps distinguished /108 | Seeds with positive pairs /6 | Normalized mean load |
|---|---:|---:|---:|---:|
|Stock|90|0|0|.950970|
|Typed|90|0|0|.950963|
|Source-conditioned conserved contrast|90|**4**|**2**|.950970|
|Matched-angle rotation sham|96|0|0|.959648|

**First real causal source-dependent event contrast for this AGN series:** source-conditioned output differs in four role pairs in two independent owners; stock/typed/sham none. The intervention changes max observed pre-latch margin by .31031 mV (sham .34338), not simply greater magnitude. Candidate total spike count exactly matches typed across the full panel, whereas sham adds six non-role-specific events. Candidate changes four spike bits vs typed: two upward crossings, two downward; all four role differences are one event and **none preserves per-pair spike count**, so not yet evidence for rate-independent semantic identity or robust language. Four of 108 fixed panel pairs only, no effect in four other owners. Source/role labels not autonomous. No inferential p-values for correlated phase windows, especially without wider population and trained receiver.

Centered ablation (same first two seeds, separately 576 real ticks): stock 0/36, ordinary typed 1/36, candidate 1/36 (the same existing pair), sham 0/36. No gain beyond typed when low tonic g_tree already removes most contrast amplitude. This argues against unconditionally centering or blindly amplifying signal. 

## 4. Direction replay: causal source ownership

Post-hoc localization, intentionally **not independent efficacy confirmation**. Reproduce seed18261 and seed18269 at both prefix89 and prefix144 and test all three role swaps in each, 12 pairs total. Capture actual local α·Δr from each role. At the same owner/state, replay only the other role's local direction, leaving native source, correction array, original g_tree, exact angle, W, route, contacts and clocks unchanged. Replay is a diagnostic extra fork, not production inference. 336 real integrated ticks, 48 tested forks plus 288 history. `direction_replay.py`, `verify_replay.py`, `REPLAY_SUMMARY.json`.

- Independently rerun original four observed role-specific events, 4/4 reproduced.
- Swap **only** the local direction: **4/4 complete bidirectional spike-pattern swaps**; every replayed A exactly matches original B and vice versa.
- All 8/8 negative pairs stay equal.
- Max difference in actual g_tree sum 3.34e-6, L2 5.91e-7, actual L2 correction angle match 4.90e-7. Same positive contact dose and original tree tensor exactly.

This supports a causal conversion of some role-dependent geometry into genuine spiking under conserved output budget, rather than an analog-only distance metric. It does not show trained knowledge or successful free response. The four events require particular naturally reached physiological states, so next work should learn a selective local coordination/credit mechanism from earlier actual event evidence, require independent source/owner generalization, protect old activity and discriminate same-count spike identities. No blanket default enabling, threshold/gain tuning, or HKB integration.

## 5. Evidence & reproduction

**5,664 actual integrated physical ticks**, 5,328 predeclared-grid and 336 explicitly post-hoc replay, across 16 phase/geometry/conserved panels plus two replay campaigns. Each tick counted exactly once, including 2,304 common-grid history ticks and 288 replay history ticks. Quick startup trials excluded. 6/6 focused tests (local angle/support/sign, underqualification, flat parity, conductance conservation, equal angle and abstention). Raw native arrays, checkpoints, and private authorization material are not included; receipts are compact aggregates, synthetic source IDs, normalized physiological statistics and error bounds, compressed losslessly. No actual language, EOS, retention, hardware energy or GPU claim. 

From the exact current checkout:

```bash
P=experiments/knowledge_core_unification
Q=$P/agn3_phase_contrast
WORK=$(mktemp -d)
mkdir -p "$WORK/blue_contact_native/upstream" "$WORK/agn2_native"
cp "$P/adaptive_geometric_neurodynamics/"*.py "$WORK/blue_contact_native/upstream/"
cp "$P/agn2_contact_conditioned/support/native_contact.py" "$WORK/blue_contact_native/"
cp "$P/agn2_contact_conditioned/agn2_native/"*.py "$WORK/agn2_native/"
export PYTHONPATH="$PWD:$WORK:$PWD/$Q"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s "$Q" -p 'test_*.py' -v
python "$Q/aggregate.py" "$Q/receipts/"182*.json.xz "$Q/receipts/"orient_*.json.xz "$Q/receipts/"conserved_*.json.xz --output "$WORK/AGGREGATE.json"
xz -dc "$Q/AGGREGATE.json.xz" | cmp - "$WORK/AGGREGATE.json"
python "$Q/verify_replay.py" "$Q/receipts/"replay_*.json.xz --output "$WORK/REPLAY_SUMMARY.json"
cmp "$Q/REPLAY_SUMMARY.json" "$WORK/REPLAY_SUMMARY.json"
# CPU native examples; all used seed/mode combinations are named in receipts/.
python "$Q/phase_scan.py" --seed 18211 --centered 0 --output "$WORK/phase.json"
python "$Q/orientation_scan.py" --seed 18233 --centered 0 --output "$WORK/orient.json"
python "$Q/conserved_scan.py" --seed 18261 --centered 0 --output "$WORK/conserved.json"
python "$Q/direction_replay.py" --seed 18269 --output "$WORK/replay.json"
(cd "$Q" && sha256sum -c SHA256SUMS)
```

Decision: **research-only causal candidate**, qualified to justify broader tests, not automatic native activation. No native tree source change, HKB, SLL or main edits.
