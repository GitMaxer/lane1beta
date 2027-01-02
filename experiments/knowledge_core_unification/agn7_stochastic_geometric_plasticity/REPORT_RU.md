# AGN-7 — Stochastic Causal Geometric Plasticity & Context-Invariant Resonant Encoding

Base `multidimensional` `b8309626574b8f291743e4d42efcfcd3101c175b`, native tree `9358e3951e07ea2ecfe53f6776d7373780f39ed5`. **Research-only opt-in**, unchanged native source, no change to SLL, decoder, ASAP, phase protection, MESH read/write or internal HKB. Only a scoped existing dendritic readout and separate small learner. No trained language checkpoint, correct token, target spike ID, forced spike, threshold edit, extra read inside a physical tick, or future-noise oracle.

## 1. AGN-6 qualification completed

[Actions run 53239321690](https://github.com/GitMaxer/lane1beta/actions/runs/53239321690), 2/2 jobs SUCCESS, 8/8 contracts on both jobs. Downloaded both ZIP receipts, checked returned SHA-256, independently recomputed from per-tick observations (`verify_agn6.py`, numerical `AGN6_VERIFIED.json`). Seeds 19201 (4×64), 19207 (8×128), **160 actual integrated CPU ticks**, enabled somatic OU. 32/32 observer-vs-stock exact spike/count/MESH/final/route; 32/32 uninterrupted-vs-scope-resume exact both random observations and state outputs; 64/64 common background uniforms unchanged when portable OU enabled; 10/10 exact runtime rollbacks. Portable vs native changes actual spikes (only 16/32 exact), float MESH (4/32), final source (21/32), expected because different random realization/law. Not blanket stock equivalence, true persistent organism restart, or CUDA qualification. AGN-6 artifacts: 18442346665 and 18440919780. No raw individual traces copied into repository.

## 2. New geometry: role and context co-exist on one native conductor sphere

Previous AGN-5B role-only view improved conditional physical cosine, but could not teach a robust map. We retain the native tree signal, the actual 64 contacts with seven disjoint lanes, and the normal integrated physical path. Define role group R=(O,R,OR) and complement C=(C,OC,RC,ORC). Each group's native alpha×seven branch contribution and FF×actual delivered contact contribution are combined as separate unit directions, then projected into the centered tangent space of the actual native output g. No reconstruction of missing contacts and no update to source hypervectors.

Let x=g−mean(g), rho=||x||, u=x/rho. Normalize the projected role r; orthogonalize context c against r and u. With eta=.35, choose
```
d = sqrt(1-eta^2) * r + eta * c
g' = mean(g) + rho*(cos(theta)*u + sin(theta)*d)
```
If both components are nonzero and the native operating point/role component fixed, changing context changes c but retains role coefficient sqrt(1−eta²)=.93675 and dual direction cosine ≥.755. This is a geometric bound, NOT a guarantee that actual physical spikes are invariant. If one component degenerates, retain only the available component; no invented direction. Each arm uses the largest shared feasible theta from .60/.45/.30/.15 (otherwise no-op), exact mean and squared L2 preserved within FP32 tolerance, no clipping. Arms computed on an equal-dose physical contact source; stock and flat/typed controls are separate. Shared admission includes all declared rotated controls, preventing different angle budget masquerading as learning; consequently the pack may be more conservative than one standalone operator.

## 3. Seven local chemical gains, learning from actual events

Each zone has 7 scalar log-gains centered within the role/context groups, abs bound .60. They change only the readout direction, not HKB, source encoding, FF/alpha/threshold, native chemistry or weights. Candidate plus/minus local gain perturbations ±.20 are evaluated on a **paired common random field**, using actual native same-state single-tick forks. The inference adapter has no access to the field or predicted future innovations; its random control direction is a separate fixed experiment seed. Actual source swap AB↔BA has exactly matched unordered stock cue. Role contrasts p,q observed on two contexts, with mean removed per zone:
```
Q = mean(center(p)*center(q))
    + .125 * .5*(mean(center(p)^2)+mean(center(q)^2))
    - .5 * .5*(abs(mean(p))+abs(mean(q)))
```
Zeros remain in denominator; improves stable identity rather than only firing count. Local election requires at least two measured positive phase responses and mean improvement over fixed baseline; proposed update scaled by the actual exposure ATP×(1−ADO)×(.25+.75 DA) while awake. Because local perturbations are simultaneous in multiple zones, this is a paired proposal election, **not an identified independent single-zone gradient**. The combined map is evaluated using independent physical CAL before acceptance. Require positive unconditioned role quality, no loss of any observed signed context contrast; B requires exact old A spike and MESH endpoints on separate physical phases. Rejected proposals are discarded, then frozen HELD evaluated regardless of success. All zeros/negative consequences preserved. Context retention is qualified only where original context distinction actually exists.

## 4. Local detached tests (no physical ticks)

6/6 tests PASS. `GEOMETRY_LOCAL.json`: 4 seed ×256 controlled fixed-physics role/context pairs; 2042/2048 jointly feasible rotations. Max role coefficient error 3.33e−16; full view mean cosine across changed context .4131, role-only 1.0, dual .8771 (minimum .7950), wrong-lane control .0882. Fixed role-only deliberately discards readout context; dual preserves bounded orthogonal context. Worst FP32 conductance sum error 8.60e−7, L2 error 1.26e−7, equal-angle deviation norm error 1.66e−7. Synthetic directions, no proof of learned semantic relations, actual spikes, or energy gain.

## 5. Physical qualification design

Two newly initialized owners, 4×64 and 8×128, enabled actual stochastic physiology/c_m=1. Each full campaign 888 actual ticks (including all ordinary histories, causal forks, same-input noise probes). FIT A and B identities disjoint, phases 1/7/22/55; CAL separate identities 8–11, phases 3/13/34; HELD independent pairs 16–19 and 20–23, phases 5/17/89. Field root is keyed by owner/stage/phase/group for paired treatments, history root separate. No learned target IDs, no HELD selection. Each fork explicitly verifies exact owner rollback, delivered g' at real CorticalColumn pre-soma callsite, actual emitted spikes, fixed native W, and MESH unchanged weights. Actual background/OU receipts identical over common zone addresses; actual masks checked under identical probabilities. Same-input repeat with common vs independent field illustrates noise-only false distinctions. Compare stock, flat, typed, full, role-only, fixed dual, afterA/B, attemptedB, matched-norm within-role parameter permutation, wrong lanes and random tangent. Report unconditional signed cosine (zero when no contrast), coverage, conditional cosine with denominators, actual equal-count differences, MESH contrast, retained context/old A, load/ATP and instrumented time. Do not equate instrumented time with production latency or power.

Planned **1,776 physical ticks** in pinned CI. At commit time pending; no claim of native superiority or learned language. `verify_campaign.py` independently checks tick arithmetic, held denominators, calibration and rollback aggregates.

## 6. Reproduction

```bash
P=experiments/knowledge_core_unification
Q=$P/agn7_stochastic_geometric_plasticity
WORK=$(mktemp -d)
mkdir -p "$WORK/blue_contact_native/upstream" "$WORK/agn2_native"
cp "$P/adaptive_geometric_neurodynamics/"*.py "$WORK/blue_contact_native/upstream/"
cp "$P/agn2_contact_conditioned/support/native_contact.py" "$WORK/blue_contact_native/"
cp "$P/agn2_contact_conditioned/agn2_native/"*.py "$WORK/agn2_native/"
export PYTHONPATH="$PWD:$WORK:$PWD/$Q:$PWD/$P/agn6_causal_random_field:$PWD/$P/agn3_phase_contrast:$PWD/$P/agn4_local_causal:$PWD/$P/agn4_cycle_followup"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s "$Q" -p test_agn7.py -v
python "$Q/qualify_geometry.py" --output "$WORK/math.json"
python "$Q/native_campaign.py" --seed 19301 --columns 4 --neurons 64 --output "$WORK/native.json"
python "$Q/verify_campaign.py" "$WORK/native.json" --output "$WORK/verified.json"
```
