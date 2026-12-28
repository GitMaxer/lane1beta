# V585 / P1 — measured process peak RSS and wider actual isolated-owner continuation

**Qualification of the existing opt-in V580–V584 package, not a new native runtime change.** Source receiver `a352312e1feddc8a0db04be4af42655a156bafc4` (`ziwago` tree unchanged at current upstream `0a8d6dcdc1cdc72f187ac3b916e3bac7499c84ed`, documentation/media/translation-only updates). Package source pinned to V584 `0d2964f07322deeb44407121bca54cfe52b234d4`, native/runtime Python fingerprint `050417b6d00732b74d34ed0791472aaf117061ad62b91d88b83a1c45111ce6e1`. No runtime or archive codec change; only a reproducible measurement probe and evidence. The maintainer's existing main detached history remains distinct. No master/weights/private corpus, default activation, merge, GPU, Windows publication or full G3 qualification.

## Measurement design and limits

Actual official public SHD test recordings 42 and 631 (decompressed asset SHA `47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3`), 48 physical event bins grouped deterministic to 128, 256, 512 channels, with native 128×128, 256×256 and 512×512 CPU GenesisSynapse owners (16,384 / 65,536 / 262,144 possible contacts, not all active). Same two distinct raw recordings for each width; no class labels trained, not independent generalization reserve. Each actual physical trajectory: 48 native ticks, one additional true 25 ms trace-aging call and real prune/regrowth after step 23; capture every second tick for 24 actual snapshot frames. Owner/seed/initial scope, current native data/layout and exact subsequent drive/state receipts independently paired across four producer arms (batch full/split, streaming full/split). Raw file/source/input digests and physical state/next-step digests stored. Source evidence repeated across arms intentionally to control comparison, not independent task evidence.

**Real OS per-process high-water measurement:** each writer and reader is a fresh sequential Linux subprocess, Torch/OMP/MKL 1 thread. `resource.getrusage(RUSAGE_SELF).ru_maxrss` in KiB sampled at actual stage boundaries; Linux `/proc/self/status` VmRSS/VmHWM and parent-sampled RSS retained in evidence. Report absolute process peak converted to MiB, includes Python/Torch/shared-library resident pages, actual native owner, parser/builder, stage and temporary allocations; not logical tensors or an inferred resident estimate. Parent supervises with a best-effort sampled 1,200,000 KiB RSS stop and 180s per-worker timeout; not an OS hard cap or proof of arbitrary production preallocation. Peak after initialization and after history/pack/publication separately recorded. Parent monitor runs no other experiment concurrently. Pilot 128×128 source42 eight fresh workers passed, not counted in the final 48. Final data includes **all** attempts and potential failures, no dropped arms. Current process-level RSS not additive for co-resident workers with shared pages. No OS cold-cache flush, hardware generalization, GPU VRAM or energy claims.

For readers, independently verify writer JSON receipt (separately provided manifest SHA), archive SHA and source fingerprint, then 8 fixed shuffled frame indices 0/5/11 before and 12/13/17/21/23 after actual morphology. One-shot vs prepared modes, each under new independent process, memo disabled. Each guarded restore binds a fresh configured recipient, checks actual full data and tensor alias/stride layout, global CPU RNG and executes the original actual subsequent drive/step. Actual wrong same-geometry configuration and tiny represented owner-budget refusal checked separately; `after_seeks` high water excludes those extra negative checks. Binding plus guarded restore time excludes next physical step; prepared setup separately measured. Only selected 8 of 24 frames are guarded-restored in each wide reader arm (all 24 per producer are matched by frame receipt across producers). This is not a full native organism checkpoint path or concurrent live owner proof.

## Actual results on 48 fresh processes (24 writer + 24 reader)

**48/48 completed, zero supervisor interventions or timeouts.** 6 width/source panels, 24 actual producer trajectories (1,152 native steps + 24 aging/morphology operations; repeated matched arms), all 576 captured frame/layout/subsequent-step receipts match across arms within each source/width. All 12 batch-vs-stream file pairs (2 formats × 6 panels) byte-identical including metadata and digests. Native morphology per wider owner actually prunes and sprouts 819/3,276/13,107 respectively; measured changed mask entries at 512: 24,384 and 24,338. No synthetic missing state reconstruction. Verified **192/192 guarded restores, 192/192 exact alias/layout and actual next physical steps, 192/192 unchanged restore RNG, 48/48 invalid config or owner-byte-budget refusals** without source mutation. Reference `summary.json` retains per-arm PIDs, hashes, stages, timings, sample cap and log status; worker per-case manifest receipt hashes are stored in reader rows. Peak observed kernel `ru_maxrss` among all children 690.7 MiB; maximum parent sampled RSS 691.2 MiB (different kernel observation method, not asserted identical). Total sum of child elapsed times 135.5 seconds, independent sequential process isolation.

### Writer peak resident memory, medians across the two source recordings

| Geometry | Format | Batch peak RSS MiB | Streaming peak RSS MiB | Absolute peak reduction | Median serialized bytes (both arms) |
|---|---|---:|---:|---:|---:|
| 128×128 | full | 258.21 | 240.16 | 6.99% | 224,999 |
| 128×128 | split | 257.81 | 240.22 | 6.82% | 143,391 |
| 256×256 | full | 344.98 | 273.71 | 20.66% | 806,994 |
| 256×256 | split | 343.02 | 275.20 | 19.77% | 497,247 |
| 512×512 | full | **690.42** | **407.50** | **40.98%** | 3,151,988 |
| 512×512 | split | **680.19** | **408.73** | **39.91%** | 1,825,418 |

Batch actually retained all 24 original captured partial/resource checkpoints, stream retained zero previous checkpoint objects in caller, using existing bounded previous raw and encoded history. Absolute measured RSS before baseline-owner generation roughly 223–234 MiB after owner creation; values above are not subtracting that base. At width512 full, the per-source matched values 690.2→406.9 and 690.7→408.1 MiB, a reduction around 283 MiB including the baseline; split 679.5→408.2 and 680.9→409.2 MiB. The split format has ~36% / ~38% / ~42% smaller serialized files (128/256/512), but does not reduce streaming's peak RSS in this panel versus full. Width512 loop-to-publication medians including capture, native ticks, encoding and publication: full batch 4,526.5→3,494.1 ms, split 4,247.2→3,212.8 ms. Encoder metrics and capture/tick phases separately recorded; no claim of intrinsic native simulation acceleration. RSS compares real process highwater in matched sequential runs, not modeled memory from tensor count.

### Guarded reader peak and timing (medians across both sources)

| Geometry | Format | One-shot peak after seeks MiB | Prepared peak after seeks MiB | One-shot bind+restore ms | Prepared bind+restore ms | Prepared setup ms |
|---|---|---:|---:|---:|---:|---:|
| 128×128 | full | 236.71 | 238.46 | 32.50 | 32.06 | 7.34 |
| 128×128 | split | 236.31 | 240.26 | 33.23 | 32.85 | 7.36 |
| 256×256 | full | 270.32 | 270.05 | 59.02 | 62.89 | 8.61 |
| 256×256 | split | 267.74 | 275.01 | 63.83 | 55.97 | 7.64 |
| 512×512 | full | 394.02 | 393.64 | 183.82 | 187.18 | 17.23 |
| 512×512 | split | 385.46 | 417.19 | 178.37 | 166.46 | 10.93 |

Reader latency is median over 16 selected restores per width/format/reader, preparation median separately; not identical to V583 96-frame repeated-seek workload. Final reader peak including two negative controls also retained (width512 split ~394 vs 428 MiB). Prepared split has lower median guarded latency at width512, but ~32 MiB larger observed absolute seek-workload high water; full prepared not faster here, so not an unconditional recommendation. Parent sample/child HWM record exact raw values; process allocator and OS scheduling vary. No memory subtraction interpreted as standalone precise index overhead, and no energy claims. Use explicit stream writer when volume/history warrants, full when simple exact seek workload matters, split when storage footprint matters; prepared only for repeated reads where memory budget permits. V584 memo stays off by default.

## Reproduction and primary evidence

[Machine-readable complete summary](summary.json) contains 48 worker outcomes, per-stage measured RSS, physical source/topology receipts, archive sizes/SHA, actual next-step receipts and timings. [Selected regression log](pytest.txt): **186 passed** (same V584 package, including existing main detached tools and native regression checks); not whole suite or GPU evidence. Linux subprocess measurement with public dataset only:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/probes/owner_archive_scale_v585.py --asset /path/to/shd_test.h5 --work /path/to/new_work --out /path/to/summary.json
# optional first single-panel pilot (not part of final result)
python tools/probes/owner_archive_scale_v585.py --asset /path/to/shd_test.h5 --work /path/to/new_pilot --out /path/to/pilot.json --pilot
```

The orchestration runs writer and reader arms sequentially, retains local actual archive files and worker evidence, verifies matched digest/frame identity, and records blocked/failed cases if any instead of silently excluding them. At source fingerprint mismatch/budget limits the strict receiver guard still refuses. Memory measurement requires Linux `/proc`/`RUSAGE_SELF`; do not infer Windows or actual user's computer from cloud measurements.

## Recommendation to integration review

This closes a specific **measured Linux isolated-owner scale/peak resident-memory evidence gap** at widths up to 512, same actual native source and unchanged archive format, not a universal release gate. The original reviewer held full isolated owner migration for receiver/config/rollback and real bounded continuation. V581–V585 now demonstrate explicit config/version/state/layout/rollback checks, independent exact native continuation and actual highwater profile at multiple widths, with adverse/default controls and negative timing observations retained. Independent reviewer can inspect this narrow package without corpus expansion. Remaining: actual target platform Windows publication/OS durability and hard resource caps in deployment, caller-owned receiver lifecycle/concurrent/alias contracts, private/full G3 verification separately if requested. No automatic native promotion and no change of main from this work. Next practical step: present this narrowed evidence package for independent review before further speculative optimization.
