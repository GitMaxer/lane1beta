# Wave32 — consolidated engineering integration and independent review

Baseline main: `fd26cfe075ec6e5f909ba0dcc4d2c4fd0354728b` (Wave31;
1147 selected CPU tests, both GitHub workflows green). Upstream integration
pinned at `fc2d3a4c10443912f2e3ff3a723645bae3d468e9` (includes the newly
added single-contact intervention study); H2S branch pinned at
`4900963d682636dd268d8648d84ae30a5315fee2` (includes #7). This is an
actual merge of their histories with independently reviewed conflict
resolutions, not replacement of main by an older branch. Individual PR
#8–15 tips are recorded in an ancestry-only consolidation merge **after**
their code and tests were incorporated in the #16 merge; the tree is
unchanged by that ancestry merge.

## Dispositions

| PR / branch | Integrated treatment |
|---|---|
| #7 volume optimization | Wave30 already normalized whole-field NO once. Use a single partition-validated helper with independent NO slices and unchanged ejection-view semantics; **no additional 16→1 saving vs Wave31**. Adopt packed CUDA input/state predicates but retain Wave30 local candidates and final computed finite guard before commit. Three grouped transfer/reduction points on valid CUDA path, not two. Preserve CPU branch and absence of NO emission skip. |
| #8 tokenizer cache | Admission bound 65,536 entries, per-piece bound 1,024 characters, lock on admission, defensive returned lists. Token identities unchanged. Cache is serialized identity: admission policy can change future cache contents, not a byte-budget guarantee or a claim that arbitrary old snapshots have new-source identity. |
| #9 representation geometry | Per-pair scale for distance and separate pooled scale for effective rank; stable difference norm, positive-probability entropy filter. Reject nonfinite evidence and retain rank-input budget. No claim of semantic equivalence, causal collapse or full G3 rank from this analysis. |
| #10 state diagnostics | Bounded mismatch paths using canonical digest; typed keys, tensor shapes/dtypes/bytes. Requires immutable inputs; alias topology and physical device are outside this digest. |
| #11 quantile memory | Exact logical row-major gather for noncontiguous values; preserve existing deterministic sample/fallback and ordinary contiguous path. Fused masked thresholds share sample and sort in native scaffold pinning; cross-checked against old scalar oracle. Stratified sampling and adaptive budget remain **offline**, not new structural pruning semantics. |
| #12 RNG | Versioned domain-separated seed derivation only; no live automatic stream changes or seed migration. |
| #13 multirate | Keep Wave30 invalid-input and completed-decay guards, cold fallback, lazy defaults. Extend stable Duhamel coefficient to near-coincident exponents with separated time constants; use ordinary expression for normal separated exponent paths. |
| #14, #15 | Necessary-condition eligibility, independent sampled trajectory checks, trusted spawn worker isolation and native fingerprint adapters remain diagnostics. No skip permission, no verified native speedup from work counters, no implicit full-resolution parity. |
| #16 consolidated extras | Native fingerprint adapter, performance observatory, stratified budget, structural-mask comparison and new single-contact intervention study. Harden budget against unsampled nonfinite active weights/overflow; stable mean and finite tolerances; reject overflowing weight mass. Paired synaptic probe hashes principal frozen cortical FF/FB/REC, Mesh routing/weights and projector, all FF/FB/REC masks, and source state; no live ablation. |
| H2S → NMDA | Explicitly opt-in, prior physical H2S field preflight before any write, local bounded occupancy, effective local D-serine only. No global pool mutation. Default-off config attr absent from runtime tree; dataclass equality still distinguishes opt-in. Legacy/default config restore removes a receiver-only experimental flag, even in compatibility restore. Both explicit OFF and chemistry ablation suppress consumption. |

## Independent evidence

- Initial review on upstream #16 (0bfa683): 170 passed, 1 CUDA skipped;
  H2S source branch: 12 passed, 2 CUDA skipped. Both had their own green CI.
- Reproduced prior volume defect: finite Ca=3e38, long dt yields nonfinite
  NO and changes old-branch SHA; Wave31 raises before write. Integrated
  implementation retains that guard including expanded batch, and checked
  packed-predicate CPU emulation. Real CUDA is not available.
- Source #13 extreme equal tau=1e-300, dt=1e300 produced NaN; Wave31 and
  integrated return resting voltage, finite state. Very short elapsed
  time with tau_m=20 and tau_ampa=60 now retains the resolvable Duhamel
  contribution instead of subtracting two rounded unit exponentials.
- Source #9 global scaling falsely identified both pairs as near collisions
  when one pair was opposite tiny FP64 vectors and another had 1e300 scale.
  Integrated pair-wise distances [0,1] and underflow-safe difference norm.
- Independent original quantile oracle compared 2 dtypes × 4 layouts × 5
  budgets × 4 masks × 6 q levels; both scalar and fused outputs exactly
  match (960 combinations each), plus 240 unmasked comparisons and native
  scaffold pinning mask equality. No sampling-policy switch in life.
- Periodic mask 262144 positions, every fourth active at offset 1, q=.95,
  256 sampled positions: exact 0.9499893188476562; old positional
  sample/fallback 0.0009170531993731856; active-rank stratified 8 seeds
  0.9470710754394531–0.948822021484375. Budget diagnostic recommended
  1024 for the specified 256,1024,4096 ladder. This exposes a possible
  deterministic sampling bias, not evidence that native G3 masks suffer it.
- Actual independent same-seed comparison against Wave31 (tiny integrated
  core, both learning flags false, route lock [0,1], five distinct unit
  inputs): exact exported SHA at initialization and each of 5 physical ticks.
  Initial SHA `283014a4361a63f95a5c0c28d5e7383e2963d0db83d94a92f85e43716ce0888e`;
  final `ce4afa7ca0cfb50223fadbfbe2f3185e551ce18539c2b44b26258567e0ee86f2`.
  CPU/PyTorch 2.16.0+cpu, seed19; not G3. Separate runtime-source SHA in STATUS.
- Repeated packed-predicate CPU emulation of GPU candidate branch at B=1/3,
  FP32/64, 28 ticks each (112 total) including silent/active/ejection paths:
  exact state SHA every tick; invalid input/state/computed overflow atomic.
  This tests branch arithmetic/admission, not CUDA speed or device parity.

## Single-contact causal study

[Upstream experimental protocol](WAVE32_UPSTREAM_SYNAPTIC_IMPORTANCE.md).
On integrated source the 96 restored controls match intact observations;
for a sole exposed cue contact 24/24 initially correct, 6/24 correct after
ablation by coincidence but 0/24 grounded retention; redundant cue contact
24/24 retained; two 24-case same-weight silent controls unchanged. This
is a small native two-tick Cortex→Mesh→Coincidence SLL experiment with
manually wired inputs and trained decoder. It is not full G3, free
language, or evidence that arbitrary contact removal is safe. The strengthened
probe rejects independent noncontact weight regression and verifies exact
principal frozen weights in each copied arm.

## Performance interpretation

[Upstream benchmark evidence](WAVE32_UPSTREAM_BENCHMARK_EVIDENCE.md).
The earlier independent review replicated the large-transpose quantile
saving (4096² with sample budget4096, 249.5× isolated CPU; contiguous
not consistently faster). Fused masked threshold calls 1.39–3.04×
on 16 synthetic cases. These are isolated calling patterns with one
CPU thread, not full-organism, G3, or GPU metrics. The prior Wave30 NO
whole-field normalization improvement is not counted twice. On CUDA,
the packed predicates reduce host reads structurally but actual
latency and strict device parity remain unmeasured.

## Release boundary

Only previously authorized code integration; no GPU/weights/checkpoint
change, no H2S activation, no new RNG migration, no stratified pruning or
lazy causal skipping. New source needs exact G3 A–G preflight. Compare
real native masks, update opportunities, retention and free continuation
before making biological or language-learning claims.

Additional independent BPE oracle: old and candidate encoded 2014 identical
calls using all GPT-2 byte alphabet characters, synthetic merge ranks,
mixed ASCII/Cyrillic/CJK/emoji, repeated and overlength pieces. With a
test-only 64-entry admission cap the new cache stayed at 64 vs 1000 in the
old cache, with exact token-list equality, not a full official vocab scan.
The final strengthened synaptic experiment repeated all 96 restored controls
and the four group summaries exactly; JSON SHA-256
`3740a9e28613db05269ee238867f56defb5922cdab6b97d11e93a08e36ad0c3c`.
Generated evidence is reproducible with
`python -m tools.experiment_synaptic_importance`; CI publishes the receipt.

Final direct old-oracle vs integrated candidate benchmark:
[24 raw measurement rows](WAVE32_QUANTILE_BENCHMARK.json). One CPU thread,
seed42, 3 warmups, 12 alternated repetitions per arm, bit-exact thresholds
before timing. Unmasked budget4096, 4096² transpose 66.1292→0.4652 ms
(142.14×); smaller transpose 2.32×/21.64×, contiguous 0.92–1.69×.
For two native masked thresholds q=.15/.90, budget250000, 18 configurations
(512/1024/2048, mask density .05/.5/1, contiguous/transpose), contiguous
1.41–1.95×. Transpose 0.47–1.91×: five of nine transposed configurations
slower, e.g. sparse512 3.912→8.395 ms. The latter is a deliberate memory
bound trade-off, avoiding flattening complete strided weight/mask
storage, not a universal speed claim. Native usual contiguous path
benefits from fused sample/sort. No measured GPU or whole-organism gain.
The exact oracle is in `tests/test_wave32_engineering_integration.py`;
the benchmark alternates two scalar legacy calls against fused calls.
