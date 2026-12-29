# CAM Phase CXXXVII — closed exact DHT/PPR crossover

**Status:** explicit detached mixed-mode experiment only. Existing
native default, complete ownership fingerprint, and original exact
accumulation order remain unchanged. No live, concurrent, CUDA,
G3, or release claim.

## Localization and research

CXXXI–CXXXII demonstrated exact ordered CSR propagation and lower
scratch with first-occurrence scatter for large episode frontiers,
but a dense concept frontier array could cost more than sorting.
The practical question is full closure cost: are preparation and
exact boundary pins amortized at the actual query count, including
an updated owner? Research motivation: [GraphIt, OOPSLA 2018](https://commit.csail.mit.edu/papers/2018/graphit.pdf)
separates computation from execution schedule, and
[CSR5, ICS 2015](https://arxiv.org/abs/1503.05032) addresses irregular
sparse kernels. We preserve native scalar numerical order and
first-witness parent, not adopt unordered SpMV or their algorithms.

New explicit modes csr_mixed_both and csr_mixed_verify choose
episode first_scatter, concept first_sort. Same bounded closed
owner and candidate compilation, no scoring, threshold or source
change. The verify mode compares actual ordered scores and parents
to the independent scalar recurrence.

## Experimental protocol

* First two fresh physical native acquisition fixtures (seed 2099 at
  load8, seed2111 at load32), 388 real acquisition ticks; subsequent
  detached reads/writes do not add organism physical ticks.
* Five separately identified synthetic input native storage scale
  fixtures (2113 load256/1024/4096/9600; 2129 load9600).
* Per initial owner, 128 source-slot queries from actual resident
  DHT addresses, alternating two-block perturbations, varying mismatch
  and top-k, same prefixes 1/4/16/64/128. 5 arms native, compiled
  candidate+lazy PPR cache, CSR sort, scatter, mixed; 2 repetitions in
  forward/reverse order. Full identical reference output/digest for
  every timed arm and exact unchanged owner.
* total_ms includes source pin, entry/exit owner fingerprints,
  validation, compilation, query kernels and exit verification.
  Separately measure initial external owner fingerprint and include
  it for cold total. No cache persists across closures; larger Q
  amortizes the preparation within the same closure only.
* 8 changed-owner rounds (32,1024, two 9600 banks, two rounds each):
  each round eight genuine native DHT writes/evictions in an explicit
  indexed data-only copy, new exact owner fingerprint, old pin
  rejected before read. Q1/Q16, all five modes, one repetition per
  mutation; write+extra pin+query is accounted. Native source slots
  replay at load32, synthetic writes at larger scale.
* 15,590 timed direct/PPR query pairs including 680 after mutations.
  Initial 896 distinct fixture/query positions, another 128 mutated
  fixture/query positions. 672 extra untimed verification pairs, 448
  episode/concept ordered raw checks per strategy (1,344 in total),
  4,265,481 traversed edges per verification strategy. All raw hash
  comparisons match scalar reference and other strategies.
* SHA256 frozen runtime source
  f72f00f192d596a2759a2ad9277c08fe70ecc20cbb8605fa0ce3e78cdfd25fb8.
  Uncompressed archive SHA256
  74ff831fd1f2e4d2a2ac214f3a90c59c1146356fcd9e0f8726f13ce2f2d7bfdb.
  Independent audit checks reference shape/digest for every prefix,
  mode-specific counters and exact raw witness, stale-owner rejection
  receipts, monotonic writes, no original owner alteration.

## Complete closure (mixed vs original native; paired median ratio)

| Load/seed | Q1 | Q4 | Q16 | Q64 | Q128 |
|---|---:|---:|---:|---:|---:|
|8/2099|0.994|0.989|0.965|0.691|1.068*|
|32/2111|1.042*|0.979|0.968|1.114*|0.941|
|256/2113|1.268*|0.860|0.924|0.935|0.955|
|1024/2113|0.881|1.058*|1.353|1.722|2.222|
|4096/2113|0.829|0.832|1.156|1.616|2.338|
|9600/2113|0.783|0.838|0.990|1.204|1.664|
|9600/2129|0.871|0.899|0.978|1.327|1.717|

* Mixed did not exceed native in both repetitions except Q1 at load32,
where gain was small; timing variability is visible in the archive and
small-fixture differences are not reliable universal thresholds.

At 9600, original native Q1 median 2.64–2.74 s, mixed 3.15–3.37 s.
One external owner fingerprint alone takes 1.36–1.42 s; two internal
full owner checks are included in each closure. With that external
pre-pin included, Q128 mixed speed ratio 1.505–1.537x, scatter
1.509–1.585x, both outperform native in both repeats.
Mixed is not universally best: seed2129 Q128 pure scatter had lowest
median closure; seed2113 Q128 mixed had lowest median closure.
1024/4096 Q128 mixed with external pin 1.984/2.033x.
At 9600 Q64 both repeats show all compiled modes faster than native,
mixed median 1.204–1.327x excluding the external pre-pin.

At the small acquired load32, an initial measured pin was unusually
slow (97.7ms versus ~4.8–5.1ms after mutation); report raw values
rather than invent a stable cache crossover. Scaled 256 remains
generally faster on original native mode, except the Q64 lazy cache
in both repeats. Thresholds suggested for **this workload only**:
native under 1024 load; mixed/cached modes at >=1024 and Q>=16
on tested 1024/4096; at 9600 begin amortization Q>=64.
No automatic dispatch admitted based on two reps and synthetic scales.

## Mutation-heavy results

Eight native detached write closures, 64 writes/evictions, 8 stale
prior-pin failures before querying. At load9600 write closure
4.33–4.97 s plus additional pin 1.21–1.27 s. For Q1 the original
scalar closure wins all mutated large fixtures. For Q16 at 1024,
mixed complete write+pin+query improves only 1.016–1.023x. At 9600
it ranges .966–1.013x over original native. No robust meaningful
advantage in these short mutation-heavy workloads. Do not equate
warm-kernel speed with end-to-end recurring owner mutations.

## Next decision

Cold owner fingerprint dominates the full closure, especially for
small Q. Rather than relaxing the pin, test exact group-wise C JSON
serialization of bounded typed canonical subtrees. Same canonical
bytes, full entry/exit verification; batch multiple small ordered
pairs and fast-path primitive sequences. Preserve native default
and compare separate exact hash implementations on fresh acquired
and scale owners. Independent multi-view sensory acquisition remains
a second promising direction, not replaced by more same-input
thresholds.

## Verification

46 focused tests, 3694 curated CPU tests (8 skipped, 15 subtests)
and 1006 NightLab passed. No native default change.
