# Block IV — exact-arithmetic efficiency, sparse routing and profiling

Version v0.4. Staging only. No protected model slot is authorized. All new
runtime paths OFF. Do not edit production, load checkpoint, change physiology,
install dependencies, or reuse historical markers. The new code has been
checked with NumPy and static source transformations; Torch execution is
reserved for the final authorized Windows child under the existing limiter.

## M. Sparse zonal routing and eligibility without skipping time

Pinned source: `ziwago/cortex/moe_cortex.py`, SHA-256
`491adf2654d8a3ed27e5bc0e41b8dc8f40de91f3a3095164c727cc4628b47231`.
The native integrate multiplies `spikes.clamp_min(0)` by all outgoing zonal
weights and scatter-adds the contributions, then applies chemical gains,
max across zones, recurrent field, source competition and clamp. It also
updates all zonal and recurrent eligibility. The graph itself is already
sparse in fanout (k=4 by default); this candidate additionally exploits
**activity sparsity**.

For finite nonnegative weights and finite spikes:

    projected[z,j] = sum_i max(s[z,i],0) * w[z,i,j]
                   = sum_{i:s[z,i]>0} s[z,i] * w[z,i,j]

Gather only rows with positive activity, in ascending source order, preserving
edge ordering and duplicate destination accumulation. Keep the output tensor
and every downstream operation as in native. Do not modify the graph, chemical
gates, tie rules, clamping, state, telemetry, refractory or clock.

Native zonal trace is

    e[z,i,k] <- clip(.85*e[z,i,k] + clip(s[z,i],0,1)
                     * 1[final_source[target[z,i,k]] == z] * w[z,i,k],0,8).

An optional second arm updates only active source rows after full-array decay,
then clamps the full trace. No skipped decay on quiet ticks. Recurrent field
and recurrent eligibility are unchanged (can be nonzero even on quiet frames).
Complexity of edge contributions changes from O(Z*N*k) to O(A*k), with
O(Z*N) active-row scan, O(Z*N) output allocation, and dense trace decay/clamp.
This does not imply a corresponding whole-organism acceleration. Floating
rounding and winner ties must be checked in actual Torch before adoption.

`lab/sparse_compute.py` implements ordered NumPy references and
`FrozenSparseRoute` scoped instance-method transformation of the pinned
integrate. Actual source AST must match loaded method. CPU batch=1 float32
finite spikes only; other CPU inputs use native, GPU rejected. Frozen graph
storage/version guarded per call; require beginning/end graph hashes and no
`.data` or untracked storage writes. No learning in this scope. The three
arms are projection only, projection + sparse trace, and adaptive (the latter
uses a fixed .15 density threshold as a profiling candidate, not an accepted
choice). Keep native as fallback. Install on isolated instance with clear
ownership of method wrappers, restore in `finally`/context exit; do not stack
unreviewed patches with evaluation-context cleanup. Shape/graph changes need
new instance and validation. No new source module is installed into production.

### Actual archive counts and exact-reference replay

`review/efficiency_audit.json` contains complete results and input archive SHA.
S025: 480 teacher rows, 2634 physical frames, 168576 zonal cell positions,
676 nonzero (0.401%), 2189 entirely silent frames, 4738 silent zone rows of 5268.
With k=4 the candidate would process 2704 active edge contributions rather
than 674304 edge positions (99.599% fewer; 249.37x ratio). This is a count,
not measured Torch time, watts, or ATP. Quiet frames still execute all native
physical updates. S019R: 384 actual Max-mode trials, 1536 physical frames,
55296 dense and 6912 active edge slots. Using archived real graph and inputs,
float32 ordered NumPy dense/sparse projections and zonal traces were exactly
equal; reconstructed activity equals recorded float32 values, and all final
source tags match. Trace parity is dense-reference vs sparse-reference, not
comparison to a saved native eligibility tensor (not present in these frames).

### Bounded local NumPy microbench (illustrative, not target machine)

Single BLAS thread, synthetic graphs, 5 warmups and 25 timed calls per arm.
For 8x512 at realized density .004883, median dense 167.257 us, sparse
63.114 us (2.65x this kernel only); at density 1, 180.698 vs 181.909 us.
For 2x32, differences are much smaller and dense can win. For 8x2048 at
realized density .004578, 565.647 vs 94.710 us. Local measurements can vary
with host load. This is NumPy ordered `add.at` only, NOT full integrate or
PyTorch speed. Do not derive a Torch dispatch threshold from these numbers.

## N. Full-vocabulary direct readout (avoid W copy)

Pinned `spiking_language.py` SHA-256
`ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4`.
The pinned Flat route builds `decoder_tokens` from `loop.token_ids` in its
canonical order. Native SLL.predict uses `W[:, list(cols)]`, an advanced-index
copy even when all columns are already in the requested order. Candidate
uses `scores.copy_(features @ W.to(features))` only if all requested IDs
map exactly to consecutive columns 0..V-1, full width, CPU. Unknown,
duplicated, subset or permuted requests use the original implementation.
All counters, source gates, feature computation and output dtype are retained.
No cached weight copy or extra head. The result still allocates a logits
vector; if W dtype/device differs, `.to` can still allocate a copy, so only
same dtype/device avoids the temporary W allocation. No vocabulary truncation.

For float32, theoretical avoided gather payload = 516 * V * 4 bytes:

| V | Payload bytes | MiB |
|---:|---:|---:|
| 6 | 12384 | .0118 |
| 4096 | 8454144 | 8.0625 |
| 50257 | 103730448 | 98.925 |

50257 is the GPT-2 vocabulary upper-size example, not measured learned
vocabulary width in a production checkpoint. No full checkpoint was loaded.
Real archive W/feature comparison: 960 NumPy matvec comparisons on actual
saved six-class heads (four captures; dwell/span/history), maximum absolute
rounding difference 2.861023e-6, zero argmax differences. Not bitwise equal;
near-tie argmax must be checked in actual Torch. `direct_readout.py` constructs
source-pinned disposable subclass, optionally combining Block I pool-first
only after separate parity. Native learn blocked; no new model allocation
in this staging release. Pool-first retains overlapping adaptive bins and
saved tick IDs; count on S025 stays 2634 -> 1264 E matvecs (~52% fewer).

## O. Share exact event computations, not stale neural results

For research route's five event sketches and three hybrids, all eight repeated
`encode` calls read the same physical span. Added `encode_many` in
`event_sketch.py`: initialize one state, advance it once per physical frame,
then derive requested banks and the phase-mass bank once. Reuse base event
vectors in hybrid. `route_innovation.py` uses this per-token local dictionary;
no cache across tokens, weights, prompts, branches or different physical spans.
Does not reuse Mesh activity or skip native prediction. For S025 the sketch
state pushes go from 21072 to 2634 (87.5% fewer), plus one phase-mass traversal
instead of two. 2400 individual-vs-shared event features exactly equal.
This improves multi-mode laboratory analysis; a production path already
computing one representation has no such eight-fold redundant work.

## P. Typed bounded frame serialization and honest energy/cost accounting

`packed_frames.py` stores binary raster via packbits, source/winner tags via
smallest signed integer width, and activity as little-endian float32 ONLY
when all values are exactly representable, otherwise float64. Base64 plus
explicit shape/dtype; strict decoded length, allowed types, element cap,
finite and bit-padding checks. Other metadata unchanged. This is a transport
codec for JSON-ready frame records, not an immutable ledger or proof of
valid chemistry/eligibility; keep raw evidence. Validate hash/ownership at
future ledger boundary. 2634 archived full frame records round-tripped exactly
through JSON; all activity payloads f4. The four numeric fields reduced from
2150072 to 1251150 bytes (41.81%); the complete compact JSON frame payload
reduced only 195512988 -> 194766838 bytes (0.382%), since upstream diagnostic
arrays dominate. Sum of individually zlib-compressed full frames actually
increased 41272250 -> 41426739 bytes (+0.374%). Do not replace archive codec
on this evidence. Candidate may help bounded numerical event storage in
Block V; compare streaming compression of real ledger before use.

`profile_kernels.py` includes bounded StageTimer (wall and process CPU time,
aggregate only), and real-class synthetic paired kernel profiles callable
inside the final authorized child, never a standalone runner. `mesh_profile`
checks 2x32, 2x64, 8x512 at five density regimes and verifies source/winner,
state/eligibility, tick, chemistry outputs, telemetry. `sll_profile` checks
canonical/permuted/partial-unknown vocabulary, 1/4/17 ticks, fresh/silent,
6/4096 columns by default. No large checkpoint, no CUDA, one Torch thread;
require source pins, protected resource admission and deadline first. Keep
full raw results and parity failures; use no candidate with mismatch.
`dispatch_policy.py` recommends only a measured, parity-passing mode for
exact shape, >=10% weighted median time reduction, no >10% median or >20%
p95 regression at any registered density. Uniform sensitivity by default;
caller-supplied workload weights must come from independently measured
actual workload, not extrapolated from 2x32. This is a lab recommendation,
not automatic production dispatch. Do not claim energy savings from counts
or CPU time; separate simulated chemical ATP from physical power/energy.

## Final-run decision sequence (no authorization in this bundle)

1. Run existing baseline + pinned-source parity with actual Torch using only
   final authorized slots. One protected job at a time; all prior limits
   remain. No repeats without a fresh explicitly allowed slot.
2. Compare native vs projection-only, projection+trace, adaptive on synthetic
   and genuine archived input streams, then same actual reduced physical
   route with frozen weights. Test source/winner exactness (including ties),
   complete state and eligibility, counters, logits/argmax and prefix stream.
   If any source or decision changes, leave that optimization OFF even if
   faster. Numerical tolerances are diagnostics, not permission to change
   branch semantics. Test fresh and silent, batch fallback and graph-version
   rejection. Compare pool-first and direct readout separately before combining.
3. Profile physical tick vs SLL feature path vs W readout vs diagnostic capture
   vs serialization. Same instrumentation in both arms; report total elapsed,
   CPU time, peak job RSS, and operation counts. Do not time logging in only
   one arm. Actual Torch kernel and route profiling still pending. If a local
   fast path is slower in target runtime, keep native. No skipping biology.
4. Only after parity and actual measured benefit prepare minimal optional
   integration patches. Keep physiology, checkpoint and production unchanged
   until explicitly authorized. Scientific priority remains meaningful BPE
   generation, not microbenchmark optimization for its own sake.

## Offline reproduction

From bundle root, ordinary Python script path, NumPy available (no Torch):

    python -B lab/test_efficiency.py
    python -B lab/audit_efficiency.py <SPEECH-019R_evidence.zip> <SPEECH-025_evidence.zip> review/recomputed_efficiency.json

Script sets BLAS thread env before NumPy import. Timings are local and variable;
all archived counts and numerical parity are deterministic. No new model jobs.
All preceding tests re-run as a small regression for the two modified shared
modules. For protected `-I -B` execution final dispatcher must explicitly
establish pinned lab/reference import path (S025 failure was missing path).
