# State × downstream RNG control — V2 lab only

## Question

Does the paired 0-versus-12-tick generation difference remain when each
prompt receives identical Python, NumPy, Torch CPU, core-Python and temporal
generator streams before native preparation, before the state ticks, and at the
start of generation?

This is a control for the already completed state intervention. It does not
identify a single physiological mediator and does not clamp any organism state.

## Frozen design

- Seeds: `20264014` and `20264015`, both already preregistered in the four-seed
  state replication; use their existing train-only raster heads unchanged.
- Split: existing four-row `dev` only; no target is read while generating.
- Arms: state ticks `0` and `12` for each seed.
- Base RNG key: registered `noise_seed=20266000`; the pinned route keeps this
  as its standard preparation/state-tick seed. A separate actual per-prompt
  alignment seed is the first 32 bits of SHA-256 over
  `ziwago-v2-state-rng:<base-seed>:<sequence-id>`.
- No changes to W, E/T/Z/R, topology, event clock, decoder vocabulary, input,
  query, physiological equations, thresholds or plasticity.
- Before `Route.run`, seed all runtime streams to the per-prompt seed, so query
  preparation starts from a matched continuation. The existing pinned route
  then resets to the registered base seed before state ticks (the seed retained
  in its standard `state_condition` provenance). Immediately after those ticks,
  reseed to the same per-prompt alignment seed. Every intervention-generated
  physical state is retained; only the downstream random continuation is
  aligned.
- Save RNG fingerprints at pre-preparation and post-state points; compare
  paired 0/12 traces for equality. Require per-sequence common seeds and
  fingerprints, identical initial weights/head/topology/preparation, and intact
  original generation rescore.

## Interpretation

If the state effect disappears, the prior experiment cannot attribute its
output differences to post-intervention physiological state alone; shifted RNG
continuation was a material contributor. If it persists with aligned RNG
fingerprints, that strengthens evidence that the retained dynamic state affects
the readout trajectory, while still not naming a causal carrier. Either result
is only a two-seed lab result. Empty outputs and exact-sequence quality remain
separate primary outcomes; the test does not claim useful speech unless exact
held-out continuations improve reproducibly.

## Implementation status

The wrapper in `state_rng_control_vi2.py` and protected runner shim under
`state_rng_runtime/` are disposable lab artifacts. The standard V2 launcher,
Windows Job Object limiter, source pins, immutable session ledger and global
slot markers remain in use. No production file or checkpoint is modified.
