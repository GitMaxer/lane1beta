# Y441 — Exact nearest common FP32 realized dose, paired ULP allocation

**Status:** detached exact arithmetic and archive witnesses only; zero new physical ticks, no native write, no treatment-outcome-driven route choice. Negative archive result matters: allowing a small nonzero common total shift does not rescue the remaining incompatible slots within the fixed bound.

## Exact finite problem

For each arm A/B, let `x` be actual current FP32 coordinates and `q` the independently established positive-support target dose. Targets must have identical exact per-slot totals and matched support cardinality. A coordinate may move at most ±16 adjacent FP32 values (ULPs) by default, must remain positive when `q>0`, preserve zero locations, and must satisfy native arithmetic `float32(float32(x+v)-x)==v` exactly. Maximum allowed absolute *common per-slot total* shift is predeclared as `2^-22` (one Y438 coarse unit). This is separate from the per-coordinate ULP bound. No target label, source identity, subsequent spike, chemistry or response enters the solver.

Every finite FP32 number is exactly an integer multiple of `2^-149`. Store candidate offset `o = (v-q)*2^149` as arbitrary-precision integer, not rounded floating point. For each arm define reachable offsets `D_i` after processing positive coordinates. DP recurrence:

`D_i(s) = min_{o∈admissible_i} [D_(i-1)(s-o) + o²]`.

Keep the lexicographically earliest step vector when the exact squared offset sum ties. Suffix minimum/maximum bounds prune only states unable to reach the declared final interval. If DP is complete, the attainable offset set is exact. In both arms final offset must be identical `s`, so intersect the two dictionaries. Choose lexicographically:

1. `|s|` (nearest exact common rational total to predeclared target),
2. sum of both conditional minimum squared perturbations,
3. smaller signed `s`, then each arm's lexicographic physical-coordinate step sequence.

This proves exact minimum distortion **conditional on the nearest attainable common total**, under the finite declared search. Report objective as exact rational `joint integer cost / 2^298`. Zero-distortion unmodified target is a trivial global optimum and short-circuits the DP; its reported one attainable witness is not enumeration of every alternate sum. Empty complete intersection is proven infeasible within constraints; hitting state limit (100,000 per layer) produces separately labeled bounded refusal, not an impossibility claim. Both refusals return no allocation, never original unverified target. Positivity, exact realized increments, equal rational sum and unchanged input hashes are reverified. A compact modular obstruction is additionally available when both attainable sets lie in incompatible cosets: for offsets A,B, if `g=gcd(strideA,strideB)` and `(minA-minB) mod g ≠0`, no common value can occur among those sets. This does not claim feasibility outside radius/total bounds.

## Executable evidence

`python -m unittest -v` (CPU NumPy): 4/4 PASS. Independent literal Cartesian oracle using FP32 bit-neighbor arithmetic and `Fraction` (not DP) checks 120 fixtures over radii 0..3, two exact rational shift bounds, 3-coordinate arms: **4 zero-shift optima, 12 nonzero nearest common shifts, 104 complete refusals** all agree on exact common sum, objective, ULP step sequence and positivity. Includes state-limit refusal, invalid dtype/NaN/unequal original totals, empty and subnormal support, changed input, altered ULP receipt, disabled offline verification. Positive synthetic example `q=FP32(.1)`, `xA=.125`, `xB=.5` yields common shift **+3×2^-27** and exact minimal joint distortion `2(3×2^-27)^2`. With zero permitted shift, it refuses. A swap of arms preserves common total and objective.

### Archived Y438 and Y439 actual current x (not prospective causal anchors)

Each original archive row is SHA-verified; temporal/slot-sham pairing requires identical source/address/field SHA/tick/column. Original archived delivered allocations are the targets; they already have same exact per-slot sum. We re-solve only on their actual current `raw_input` FP32 coordinates and ignore all downstream observables. Those current inputs **were recorded after earlier treatment**, hence the resulting witnesses are retrospective only: changing a previous allocation could change later x, and prospective sham x is unknown.

| Archive | Paired slots | Originally exact both arms | Offline exact-target witnesses | Nonzero nearest-common | Incompatible |
|---|---:|---:|---:|---:|---:|
| Y439 (27641/43/47) | 192 | 189 | 190 | 0 | 2 |
| Y438 (27631/33/37) | 192 | 190 | 191 | 0 | 1 |
| Total | 384 | 379 | 381 | 0 | 3 |

Across the five original mismatched *slot pairs*: two regain exact target with finite ULP reallocation, three still have zero intersection, even allowing ±one coarse unit of common total. This is a joint-pair result, not a count of individual-arm fixes. At radius 32 (prespecified sensitivity only), unchanged answers and modular certificates. No new native or causal matched-pair count is claimed.

| Refused archive | Slot | Complete attainable counts A/B (±16) | Modular stride g | Nonzero residue |
|---|---|---:|---:|---:|
| Y438 owner 27631, source b23195f8… | col 0, index 1 | 99 / 528 | 2^-33 | 2^-34 |
| Y439 owner 27643, source 3d129cf3… | col 0, index 2 | 137 / 144 | 2^-29 | 2^-30 |
| Y439 owner 27643, source 6c6d905c… | col 0, index 2 | 137 / 144 | 2^-29 | 2^-30 |

All three failures are incompatible arithmetic lattice residues within declared ULP and shift windows, not just poor choice of fixed `q` sum. Relaxing target total alone does not solve these constraints. The raw archive SHAs, source/slot pins, exact steps and offsets, state counts, and non-intersection certificates are in `summary.json`; detailed full-slot `actual.json`, `y438_actual.json`, `radius32_actual.json` can be regenerated by `run.py`:

```
python run.py --radius 16 --out actual.json /path/to/y439/27641.json /path/to/y439/27643.json /path/to/y439/27647.json
python run.py --radius 16 --out y438_actual.json /path/to/y438/27631.json /path/to/y438/27633.json /path/to/y438/27637.json
```

## Causal boundary and next step

API requires explicit `scope='anchor_only'` or `'offline_witness'`. Offline witnesses cannot pass `verify_current`; anchor verification checks exact unchanged predeclared x/q pin, support, ULP steps, rational total and actual realization. This is not a trusted signature or native write lease. **Do not choose a route or perturbation by reading both treated trajectories and then claim a fair intervention.** Future sham x is not known at anchor time. An honest next experiment can choose a shared lattice/quantization schedule using pre-treatment anchor inputs and a declared conservative arithmetic envelope, then verify actual realization in each arm without treatment-driven reselection. Failure must remain counted as a failed matched-control opportunity. Configured x magnitude, real current, metabolic cost and downstream efficacy are distinct. No change to physical route, learning or model defaults.
