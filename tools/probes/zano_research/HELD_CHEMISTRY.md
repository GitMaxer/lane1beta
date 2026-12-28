# W2 availability and W13 exact disjoint diffusion boundaries

Detached pure held-operator reference, not a native receptor model, volume
owner or new physiology. Earlier pure reversible receptor binding is
already present in `ziwago/chemistry/receptor_kinetics.py`. The genuinely
missing W2 operator is held **availability** (desensitization/recovery)
given independently held occupancy. The missing W13 exact ingredient is
conservative pair diffusion when the positive-rate edges are disjoint.
The remaining overlapping graph split is an explicitly approximate
diagnostic.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.probes.zano_research.held_chemistry
python -m pytest -q tests/test_zano_held_chemistry.py
```

- Availability solves the scalar held ODE
  `da/dt = recover*(1-a) - desensitize*occupancy*a`, with bounded fractions
  and finite nonnegative rates. It is not the exact coupled
  binding/desensitization ODE when occupancy evolves during the interval.
  At initial availability .4, desensitize 2, recover .3, two unit
  intervals: occupancy 0→1 gives .173052239, 1→0 gives .375831816,
  collapsed average .5 gives .243338606. Equal mean drive is not enough.
- Equal-volume nonnegative field and symmetric exchange rate. Exact
  real-arithmetic pair update uses `-.5*expm1(-2*r*dt)` mixing. Disjoint
  pair generators commute; overlapping positive edges rejected.
  Zero-rate edges inert, duplicates rejected. 120 independent FP64
  matrix-exponential comparisons max abs difference 2.66e-15, max
  represented mass roundoff 1.78e-15. **Not a bitwise floating-point
  claim**. Bounds 256 nodes, 4096 edges, finite represented fields; no
  stateful owner, no caller mutation.
- Overlap falsification, equal-volume chain 0–1–2, rates 1, interval 1,
  initial (1,0,0): exact matrix exponential
  (.525570899,.316737644,.157691457); forward pair composition
  (.567667642,.245421090,.186911268); reverse
  (.567667642,.432332358,0). Both pair compositions are conservative,
  but neither is exact. Canonical symmetric Strang approximation L2
  at 1/2/4/8/16/32 subdivisions is .0305673/.00804915/.00203235/
  .00050924/.00012738/.0000318495. Explicit bounded subdivision is not
  physical tick skipping or an exact solver for overlapping contacts.
- Actual current native `VolumeTransmission` is a different operator:
  persistent NO field decays locally; emission is spatially convolved
  using fixed normalized kernel with zero padding. Starting with mass 1
  at cell 4 and no source, actual NO after 1 ms equals byte-exact
  `old * exp(-1/1000)`; mass .99900049, cell 5 stays zero. A conservative
  pair with rate .33 would move .24157433 to cell 5. Actual fresh source
  mass edge vs center .60274225/.99950016; a closed conservative equal-
  volume exchange does not account for that zero-padded boundary.
- Current native H2S occupancy is algebraic on the actual volume field
  `H/(1+H)`, not stored availability/desensitization. Actual measured
  four 100 ms alternating active/silent volume steps gives occupancy
  .0908403/.0907027/.1663200/.1660890. Applying this independently held
  observation to the hypothetical availability model gives
  .8682775/.8018218/.6880546/.6387832; these never enter native NMDA
  or any receptor owner. Existing pure reversible binding on
  concentration one over 0.1 with unit rates gives .09063462 vs
  algebraic occupancy .5, another non-equivalence.

Nine focused CPU tests pass, peak RSS 253420 KiB. Native source
guard pins volume e5085d914e96b2580c48f45f868049066e65539be948b9d5700d1721cad27d67,
receptor_kinetics c2de394b3d26038f879c53246dc72e852522f5255ce417e2afa8bdda57789097,
and agents 257d6e8737852e3afd0134f6f43b2f4cdaeb15afcd594029f7bb92817d0b3c40
on base 1a315fd. No default import, live chemistry, phase/clock or graph
changes, calibrated rate claim, native G3/GPU or performance claim.
