# CAM LXXVII: selective current-main review handoff (no main publication)

Review receiver: exact published main pin `5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f`. Current research work continues on `research/cam-flat-dynamics-20261227`, not main. This handoff is selective evidence and portable patches for independent review, **not** a proposed blanket merge or default activation of the research portfolio. Issue [#21](https://github.com/GitMaxer/lane1beta/issues/21) remains its original I–VII scope; [roadmap #24](https://github.com/GitMaxer/lane1beta/issues/24) describes independent branch-review work. No issue or PR was expanded by this experiment.

## Priority 1: narrow LXVI native correctness fix

On untouched exact-main source, real native route [0,1] → [1,2], zone0 had 32 spikes in the earlier actual active frame, deliberately cleared current dormant buffer 0, and valid terminal credit was rejected. The fix authenticates against separate existing last-active owner cache/tick and separately verifies final inactive actual frame/live zero buffer. It neither revives dormant spikes as current recurrent input nor bypasses the evidence check. [LXVI full report](CAM_PHASE66_NATIVE_SCALED_FACTORIAL_2026-12-28.md).

- [Portable minimal native patch](CAM_PHASE66_MAIN_PIN_MINIMAL_SPIKE_FIX.patch), SHA-256 `cf40bcd1453d4972d3d83709aa4dcdc98c2c3f736c1785a9d65c007895b098f1`, applies cleanly to the exact pin in an untouched local copy.
- Independently patched disposable exact-main copy: 18 focused passed (six new actual native regression/tamper cases and twelve existing credit-owner tests). Five tamper controls reject before mutation.
- [Supplemental route reacquisition regression patch](CAM_PHASE77_MAIN_PIN_REACQUISITION_TEST.patch), SHA-256 `99dc1364856438899d0ad8cfc768c6810ca719b3e07a03f0137acdf7449dcdb3`, checks actual routes [0,1] → [1,2] → [1,2] → [0,2] → [1,2], zone0 last-active clocks [1,1,1,4,4], dormant-current zero, exact same-owner checkpoint restore, terminal credit correctly uses the latest active frame. Focused supplemental test passed (1.75 s).
- Full exact-main workflow CPU contract selection plus six LXVI native cases and supplemental reacquisition: **3,588 passed, 66 skipped, 63 subtests** (204.32 s). Separate exact-main NightLab/native generation selection: **1,007 passed** (83.27 s). Different test selections from the research branch; do not sum them or treat this as integration of all research. The research LXVI commit independently also passed GitHub Tests and Python syntax.

Both portable patches were subsequently applied to a fresh pristine local exact-main copy (not merely apply-check); resulting native/test file bytes exactly matched the independently full-tested copy, and all 19 combined focused tests passed (4.01 s). Current main itself has not been edited or pushed. This is a standalone correctness candidate; no dependency on plasticity experiment adoption.

## Priority 2: standalone exact checkpoint streaming codec (LXII)

[Portable standalone patch](CAM_PHASE77_MAIN_PIN_STREAM_CODEC.patch), SHA-256 `2b58f214ff6728bcc07bfee6d5c7c0404bf955dafc3297159c71d0a0e9cd20ba`. Exact-main disposable source copy receives only a new research module/package and its focused tests; no core runtime or native loader edit. Clean apply-check on the pin, 3 focused tests passed (1.31 s). A separate pristine copy then applied the portable patch itself; module and test file bytes matched the original isolated test copy, and all three focused tests passed again (1.31 s). Actual native current-main own export → four true Life ticks → target export → authenticated neighbor-streaming delta → byte-identical reconstructed ZIP → exact ordinary native runtime restore. Base 2,051,126 bytes, target 2,184,128 bytes, delta 166,038 bytes (7.60% of target, not a comparison against zlib or G3 ratio). [Independent actual result](cam_phase77_main_native_stream_result_2026-12-28.json). [LXII broader measured reference comparison](CAM_PHASE62_NATIVE_STREAMING_CHECKPOINT_2026-12-28.md) reports narrow codec-process memory/encoding and archive-size tradeoffs separately.

Reproduction in the disposable exact-main copy with the standalone patch: `PYTHONPATH="$PWD:$PWD/tests" python path/to/cam_main_native_stream_port.py` (script is included in the research branch). Only opens its own generated local test checkpoint; no untrusted deserialization or protected master data. No main write.

## Priority 3: independently reviewed detached metadata index (XLVIII)

A collaborator's [public review in #21](https://github.com/GitMaxer/lane1beta/issues/21) independently examined detached candidate `5ab343b562d7b3004dccbe2066b13084382c78e4` on this main pin. They reported 30/30 focused tests, 4,200 randomized queries and 28,500/28,500 separate metadata benchmark agreements; median metadata-only speedup approximately 4× at64 records/8 keys and 16× at512/8 keys, amortization5–10 same-snapshot queries. This is independent metadata evidence; there was no native DHT/live wiring or main publication. Cite their review rather than duplicate or claim to own their candidate. The same reviewer reported a conditioned sleep vs awake-idle sham with equal heldout recovery, so sleep restoration cannot be causally attributed to replay.

## Additional evidence-ranked research candidates, not current-base ports

- Exact ephemeral physical eligibility carrier LVIII and lazy decode LXVIII: verified paired source/clock/state equality and narrow decoded tensor peak −75%; [LXVIII report](CAM_PHASE68_NATIVE_LAZY_ELIGIBILITY_2026-12-28.md).
- Exact DHT archive SBC dictionary LXXV, standalone native DHT-only1024 stores raw −42.6%, full small checkpoint −0.24%; [report](CAM_PHASE75_NATIVE_DHT_CODE_CHECKPOINT_2026-12-28.md). Not yet a minimal main port or live memory reduction.
- Signed native Mesh residual certificate LXXIII: strict 0.001 prior63/81→81/81 on same source, actual payload24,188→6,980B, admitted max normalized row L1 .000325. This is a bounded **approximate** transport intervention and requires actual larger/device qualification; [report](CAM_PHASE73_NATIVE_SIGNED_RESIDUAL_2026-12-28.md).
- Explicit bitemporal/context qualification LXIX: true native source admission with no unresolved positives on declared fixture, but only35/360 known consumer comparisons positive; preserve missing-access limitation. [Report](CAM_PHASE69_NATIVE_QUALIFIER_LATTICE_2026-12-28.md).
- Historical projector margin LXVII is promising but confounded by overall step attenuation: larger and frozen history-blind donor controls planned, not automatic promotion. [Report](CAM_PHASE67_NATIVE_HISTORICAL_MARGIN_2026-12-28.md).
- Negative performance or insufficient utility: CA3 local completion variants including LXXI, sparse Mesh LXXII and PPR compiled adjacency LXV. Retain tests/diagnostics and do not enable.
- Cumulative ordinary default parity LXX is exact bounded CPU evidence versus the **research cycle start** (not current main); [report](CAM_PHASE70_NATIVE_DEFAULT_PARITY_2026-12-28.md).

No real G3 master was available, no CUDA device or user GPU performance test; user hardware has 6GB GTX1660Ti class capacity. No protected master or user checkpoint changes. Every experimental path remains opt-in. The appropriate next engineering action is independent narrow review, with fresh main pin verification before any merge and real G3-specific preflight on an exact combined revision.

G3_tested=false; release_permitted=false.

## Research branch verification
Current main was rechecked with git ls-remote at 08:44 UTC and remains at the exact pin above. Research branch combined last-active + reacquisition + existing credit-owner tests: 19 passed (3.49 s). No runtime change from LXXVI; its same-source gates were 3,411 CPU passed, 8 skipped, 15 subtests and 1,007 separate NightLab passed. Those prior full gate counts explicitly exclude this newly added reacquisition test; the latter was run in the focused selection.
