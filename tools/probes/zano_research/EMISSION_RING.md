# W11–12 bounded emission receipt ring

Detached portable reference, not a live graph/clock owner. W11 sparse
history projection applies the current contact weight when reading an
earlier raster; W12 history preserves raster positions but does not bind
the contact parameters at emission. These are different contracts under
in-flight plasticity. The main Phase6 binary packed ring retains observed
history identity; this module instead preserves immutable individual
contact payloads, with no attempt to replace that raster ring.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.probes.zano_research.emission_ring
python -m pytest -q tests/test_zano_emission_ring.py
```

- Explicit absolute contiguous physical ticks, bounded positive delay
  1–64, up to 4096 stable contact identities and 4096 sources/targets.
  Every enabled contact on every tick creates one immutable FP64
  represented payload including signed zero; emitted target, source,
  weight, amplitude, emission tick and due tick remain bound.
  Later weight, source, target, delay and enable changes cannot alter
  an already emitted receipt. Duplicate coordinates are not coalesced.
- Ring depth+1 buckets, at most contacts×depth pending receipts; O(E)
  input scan and receipt allocation per tick, not sparse acceleration
  or a peak RSS claim. No graph mutations or native callbacks accepted.
  Snapshots are immutable tuples with strict chronology, bounds, unique
  identity and represented-payload validation, but cannot authenticate
  a caller's historically forged graph provenance. Invalid ordinary
  input/product/snapshot leaves the previous complete state unchanged.
- Independent chronological scalar heap reference: 36 randomized
  dynamic-topology/weight/delay schedules, 3456 physical ticks, 167049
  delivered receipts exact including payload sign bit. Repeated snapshot
  restore across wraparound. Three focused CPU tests pass. Audit RSS
  257248 KiB including Python/Torch imports.

## Native falsification

Actual current `ziwago.scco.core.Compiler` is an isolated experimental
compiler, not live Flat. It reads the current delay and weight against
raster history and applies arrival-time chemistry. At constant release
1.0, single binary emission at tick 0, initial weight .25 and delay 3:

- Fixed parameters: actual compiler and emission ring deliver .25 at
  tick 3, no native output spike at threshold .7.
- Weight changed at tick 1 to 1.25: actual compiler delivers 1.25 at
  tick 3 and emits a native output spike; immutable emission receipt is
  still .25. The latter is not installed into the compiler.
- Delay changed at tick 1 to 1: actual compiler delivers .25 at tick 1;
  immutable emission receipt delivers .25 at tick 3. No in-flight
  event equivalence.

The actual current production-class `ReferenceInvariantLagPLVRouter`
is a delayed phase/rate observer, not a weighted event delivery owner.
After an actual two-column pulse, changing delay 3→1 before the next
step changed measured directed transfer 0→0.01999999955, because the
current lag selects history. This does not imply a native in-flight
receipt bug and the observer should not be reinterpreted as delivery.

Even fixed-weight linear projection is not generally bitwise exact
under CSR duplicate coalescing: actual Torch FP64 sparse projection
for two coincident contacts .1 and .3 with amplitude .1 gives
0.04000000000000001, while individually rounded products in contact
order give 0.04. Signed/rounding/eligibility and arrival-time receptor
ownership must be explicit. The new ring stores receipts rather than
assuming CSR arithmetic equivalence; no active delay semantics,
chemistry, topology, checkpoint or owner is changed.
