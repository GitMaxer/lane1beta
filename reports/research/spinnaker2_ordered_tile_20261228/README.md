# Portable ordered Mesh tile — C99 host conformance towards SpiNNaker2

**28 Dec 2026 UTC+02 · research-only code. No device, SDK, CUDA, runtime changes or checkpoint.** Pinned main `30bda21e216b1053e730d6742d43dbf687bda868`, actual `ziwago/cortex/moe_cortex.py` Git blob `8690738c5bd0667d8a13f23a9f4ca4b4592d9779`, SHA256 `e9be382b084c3362a0b91b920e80ef766a634adf9f653e3f12063db665a2c7d9`. This is the next P1 branch of [Optimization research](https://github.com/GitMaxer/lane1beta/blob/3483767735bd49e0edbdc2531bdf9b4c806b11c3/reports/research/optimization_research_20261228_1h/NOTES.md) after the [negative Python ordered reverse-index CPU probe](https://github.com/GitMaxer/lane1beta/blob/9c1c9d516a45177560fd0d73151986677da605be/reports/research/ordered_mesh_routing_20261228/README.md).

**Decision: preserve the compiled portable serial arithmetic reference, but keep ordinary CPU scatter.** Actual host tile results are exact in the finite qualified scope and promising as a small isolated on-board conformance workload, not evidence for actual SpiNNaker2 feasibility/speed, nor a CPU runtime optimization.

## Candidate kernel and scope

`ordered_tile.c/.h` are original C99, no external SDK code or runtime dependency. A call handles one zone's contiguous tile of 1–64 native output destinations, one dense B1 FP32 source vector (1–1024), K≤4; explicit maximum 2048 incoming original slots. It reads a compact uint16 array of offsets and original local ordinal `source*K+slot` plus exactly those current FP32 edge weights. Stable ascending order for each destination, +0 initial accumulator, separately rounded binary32 multiplication and addition (volatile intermediates and no FMA contraction). Negative finite spikes clamp as stock; signed -0 is not dropped. Every slot stays distinct including several slots from the same source to same destination. No persistent duplicate dynamic W or allocator. A fixed bitset validates that no original slot appears twice in one tile; host validates every slot belongs to its actual destination, global full coverage once across tiles, owner/shape/generation/raw topology digest. C does not know the authoritative Mesh target map by itself.

The C API explicitly rejects impossible lengths, geometry, misaligned/null/overlapping ranges, invalid/unsorted/duplicate ordinal, inconsistent offsets, negative weights, nonfinite operands, and finite-operand arithmetic overflow. Every refusal leaves caller output bytes unchanged; a private stack stage is copied out only after successful full calculation. It cannot prove an arbitrary numeric pointer is mapped memory; caller must own valid disjoint typed buffers. This is a synchronous checked component, not a network parser, authenticated transport, whole-organism lease or multi-threaded cache. At a future target FP32 round-to-nearest/even gradual underflow is mandatory; ARM FPSCR FZ/DN/rounding and ABI have not been tested. Finite-input overflow deliberately refuses instead of returning stock inf, no equivalence claim outside the supported finite-output face.

Host plan `host_probe.py`: immutable tile index bytes, exact target identity/version/raw hash; never caches copied weights across calls. It packs one tile's *current* W at a time, retaining no duplicate full W. Host synchronously checks complete spikes and W bytes/version before/after each whole projection and topology before/after. This is diagnostic, not a concurrent lock; fresh owner and explicit reprepare after restore are required even if bytes are unchanged. No native runtime imports from this report folder; test-only scoped replacement in a disposable replay, stock recurrent scatter untouched.

## Host reproduction

Run from the pinned repo root (pre-existing Python, Torch, NumPy; tested Python 3.12.16/Torch 2.16.0+cpu/NumPy 2.3.5). Use an isolated temporary build directory. Do not run `python -O` because assertions qualify the test and benchmark. Example:
```bash
P=reports/research/spinnaker2_ordered_tile_20261228
B=$(mktemp -d)
SOURCE="$PWD/$P/ordered_tile.c"
FLAGS="-std=c99 -O2 -Wall -Wextra -Werror -pedantic -fno-fast-math -ffp-contract=off -fexcess-precision=standard -fPIC"
gcc $FLAGS -fstack-usage -c "$SOURCE" -o "$B/ordered_tile_core.o"
gcc $FLAGS -DLANE_HOST_HARNESS -shared "$SOURCE" -lm -o "$B/libordered_tile.so"
size -A "$B/ordered_tile_core.o"
objdump -d "$B/ordered_tile_core.o"
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH=$PWD python "$P/host_probe.py" --library "$B/libordered_tile.so" > "$B/receipts.jsonl"
```

Actual cloud host GCC Debian 14.2.0 x86-64, strict flags above, `-DLANE_HOST_HARNESS` only for host fenv/clock helper, no board SDK or cross compiler. Ordinary pure kernel host ELF object `.text=1345` B, `.data=0`, `.bss=0`, scalar constants 20 B; `size` text category incl metadata=1469 B. GCC host static stack usage 808 B (compiler-dependent); no unresolved symbols in that host object; host disassembly explicitly `mulss` then `addss`, no final multiply-add instruction, negative `-ffast-math` compiler test refused at compile time. Host helper validates round mode and gradual-underflow behavior. Direct smallest positive FP32 subnormal result raw uint32 1, -0 and negative finite input both accumulate +0 bits. No ARM GCC/Clang target toolchain or CUDA on this computer; no actual target object, cycles, FP ABI or portability claim beyond original C99 groundwork. Build/link against a verified approved PE toolchain later; report object section sizes and test real FPU modes there. `build.log` records host build/architecture/compiler size and source hashes; final raw run `receipts.jsonl` was produced by unmodified published host code and returned exit 0.

## Exactness and refusal results

- 10/10 density/geometry actual native-initial topology 4×256, 16×1024, five densities; compiled C projection, actual native stock `_project_zonal_events` and independent source-major scalar FP32 oracle all byte-identical.
- 12 direct refusal controls preserve output bytes (bad order/address/duplicate ordinal/per-dest offset, invalid geometry, negative/nonfinite operands, overflow, one beyond cap, output/source alias). Exact 2048 incoming slots accepted; 2049 refused. Empty observed tile produces +0, not omitted; target-map all-hot overflow of capacity refuses plan before transfer. Collision positive multiset 2^24,1,1 stays 16,777,216 in order; reversed order explicitly rejected. Duplicate destinations/signed-zero/subnormal case exact vs stock/oracle; smallest subnormal and negative inputs independently validated. Stock finite overflow yielded one inf, candidate explicitly refused. Schema and dynamic weight tests use actual native map; in-place changed W changed output with exact native parity. Target clone, version change, and byte change through storage alias all rejected.
- Genuine fresh native Cortex `step` from two independent seeds (4×256,64 input, no learned checkpoints); synthetic *input vectors*, but actual native observed `ZoneEventFrame.spikes_by_zone` and route/mesh fields, `learn=False`. Legacy path with no integrated chemistry; not native Flat language training or EOS. C projection compared with native stock and scalar oracle on all 16 observed frames (8/16 source-eventful and fresh final-source). Scoped disposable same-map Mesh replay with C candidate, stock recurrent scatter unchanged, compared with actual producing stock Mesh: activity/winner/final source/optional eligibility byte-exact and complete exported Mesh SHA identical each tick. Two exact pre-state restorations via native load/restore, old plan rejected on replacement, re-prepared. No module/default changes.
  
| Seed | Physical Cortex step receipts | Source-eventful/fresh | Source nonzeros | Fresh / rec / silent destination totals | Mesh replay SHA / restore |
| --- | ---: | --- | ---: | --- | --- |
| 71 | 8 | 4/8 | 1259 | 768 / 1024 / 256 | exact |
| 97 | 8 | 4/8 | 1254 | 760 / 1032 / 256 | exact |

Only source hashes/counts, generated fixture route ids, and actual qualified digest receipts; no private data.

## CPU performance: negative full host route

Final unaggregated timing rows in raw file. Stock and entire checked C host packing/ABI/geometry/digest projection wall medians in µs per call from five warm blocks (20 stock calls, 3 candidate calls per block). The C-only worst-edge 64-destination prepacked tile includes C validation, multiplication/accumulation/output and process CPU `clock()` (three batches ×512 calls, not elapsed wall or device clock; no Python per-tile overhead in timed loop). Non-matched scope: tile and whole stock are not comparable as speed-up. Shared cloud host; times varied across repeats. No timed full Cortex/Mesh or energy measurement.

| Z×P | Requested density | Whole stock wall µs | Whole checked host C wall µs | C checked one tile process µs |
| --- | ---: | ---: | ---: | ---: |
| 4×256 | 0% | 11.50 | 274.35 | 1.04 |
| 4×256 | 0.1% | 11.58 | 269.24 | 1.04 |
| 4×256 | 1% | 11.26 | 281.80 | 1.04 |
| 4×256 | 10% | 12.62 | 313.64 | 1.26 |
| 4×256 | 100% | 13.34 | 277.30 | 1.03 |
| 16×1024 | 0% | 68.59 | 8258.21 | 1.31 |
| 16×1024 | 0.1% | 76.64 | 4564.39 | 1.40 |
| 16×1024 | 1% | 67.45 | 4875.99 | 1.26 |
| 16×1024 | 10% | 63.45 | 4425.72 | 1.37 |
| 16×1024 | 100% | 87.74 | 4630.40 | 1.43 |

Preparation median 4×256 7995.86 µs, 16×1024 102723.83 µs (three single calls; stable sort, exhaustive independent segment membership and global coverage validation on host). No per-call CPU win and no break-even. Candidate includes 256 separate ABI calls for 16×1024 plus packing/digest/validation, and C checks even inactive operands; CPU stock is much faster. Earlier preliminary runs also negative, not pooled. Do not integrate C as default CPU backend. No inference from local tile CPU time to M4F, GPU, full Flat latency or performance.

## SpiNNaker2 memory and transport feasibility arithmetic (not measured)

Primary sources (28 Dec 2026 lookup):
- [Official py-spinnaker2 hardware architecture](https://spinnaker2.gitlab.io/py-spinnaker2/tutorials/deep_dive/06_hardware_architecture.html): M4F single precision, 152 physical PEs of which 148 available to applications; roughly 32 KB code and 96 KB data per 128 KB PE SRAM. Neighbor access is not additional local memory. This is the documented configuration, not available application free memory.
- [Official custom model guide / linker](https://spinnaker2.gitlab.io/py-spinnaker2/advanced_topic/custom_model/custom-model-guide-hw.html): ITCM 32 K and DTCM 96 K linker map. These are configuration/version-dependent; actual model code, error logs, data-spec, DMA buffers, communication, interrupts, recordings and stack must fit.
- [SpiNNaker2 chip primary paper, 2026](https://arxiv.org/abs/2607.24396): 128 kB PE SRAM and 1 Gbit UDP Ethernet chip interface, UDT/reliable transfer overhead, C bare-metal toolchain and host memory block transfers. No board reserved or contacted.

| One 64-destination tile | Absolute payload cap (bytes) | Actual worst 16×1024 initialized tile (bytes) |
| --- | ---: | ---: |
| One zone source FP32 1024 | 4096 | 4096 |
| Destination offsets uint16 65 | 130 | 130 |
| Original ordinal uint16 | 4096 (2048 slots) | 596 (298 slots) |
| Tile current weights FP32 | 8192 | 1192 |
| Destination FP32 outputs | 256 | 256 |
| **External array total** | **16770** | **6270** |

Host fixed stage 256 B and uniqueness bitset 512 B are within *stack*, not another persistent full W. Absolute cap 16,770 B external payload; example conservative arithmetic 16,770 + 4096 assumed stack + 16,384 assumed SDK/DMA/log reserve = 37,250 B against 98,304 B nominal DTCM; 61,054 B remainder in that hypothetical budget, not actual free device memory or a claim that the chosen SDK reserve is sufficient. Stack reserve includes stage/bitset; real cross-compiled map and high water must replace host stack figure and arbitrary reserves. Host x86 code size 1.3 KB is not ARM ITCM size. A later tile build must leave enough ITCM for platform and communication. Actual initialized 4×256 max 272 incoming and 3042 B max payload, actual initialized 16×1024 max 298 incoming/6270 B. No guarantee other trained topology fits 2048; split/replan or refuse without truncation. All-hot counterexample intentionally refused.

One 64-output tile per zone yields 16×(1024/64)=256 tiles, exceeding 148 available PEs for one tile per PE per chip; multiple tiles/PE and other allocations change placement, so not a proof of chip count. A 128-destination design (not this kernel) would yield 128 tiles if one per PE, no other workload; separate memory/latency tests required. Actual static tile offset+ordinal payload across all 256 tiles = 164,352 B; every native source ordinal covered once. Current tile W transfer if naively gathered from host for all tiles = 262,144 B per frame. The identical 4096 B source vector for every tile of a zone, if separately replicated on host links, totals 1,048,576 B per frame; the actual source field itself = 65,536 B, not 1 MiB. On-chip fanout and persistent authenticated weights could reduce transfers, yet are entirely unmeasured.

**Do not design a full per-tick host offload from the one-tile C result.** For 16×1024 raw source and per-zone output FP32 field each 65,536 B, a serial causal whole-frame send→device compute→receive over one nominal 1 Gbit/s link has ideal bandwidth-only per leg 65,536×8/10^9 s=0.524288 ms, serial sum 1.048576 ms, before compute, protocol/headers, errors, queues, DMA and host overhead. Full-duplex pipelining, tile streaming, multiple links or alternative board topology change that bound. Biological 1 ms state tick is not automatically real-time 1 ms host turnaround. Adjacent on-chip computation/valid event encoding would be necessary to claim real-time acceleration; measure before assuming.

## Proposed exact host-to-PE transfer boundary (not implemented)

Before device execution separately qualify the actual linker, platform toolchain and FPSCR state (round-nearest/even, denormal handling, no fusion). Explicit versioned wire envelope in fixed-width little-endian arrays, source/tile/owner address, topology digest/generation, physical tick and observation mask, weight epoch and SHA/length for each sent region, verified exact coverage and ordinal membership on host. C receives only validated typed arrays, not network bytes. One physical tick must observe all required sources or fail closed; duplicate/late/drop/wrong-owner/out-of-range/overflow reject, no zero substitution for missing events, no dynamic weight change mid-frame. At a live integration boundary verify stale plan after reset/restore/weight updates and rebind exact mapped state; accumulate only original-order sums, return one exact receipt per tile with digest, assemble only full unique destination coverage. Do not let a partial or failed host transfer mutate current Cortex/Mesh state. On-device profiling, total packet and byte counts, link roundtrip, SRAM peak, clocks, actual output/state parity on small approved public fixtures, and measured energy precede any scaling claim. Then only evaluate actual frozen owner/native full vocabulary, physiology, learning/retention, learned EOS and exact rollback. No ASIC, approval, SDK integration, GPU or physical hardware claim.

Main advanced independently during this work to `4aa429014f4a06ddc96b5140081389e98d477b6b` (Mesh blob remained identical); this report retains and does not silently repin the exact tested parent `30bda21`. No CI invoked for this report-only branch. Main, other branches/defaults, protected weights and canonical docs not modified by this work.
