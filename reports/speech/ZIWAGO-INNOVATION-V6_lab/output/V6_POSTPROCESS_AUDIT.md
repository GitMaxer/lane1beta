## Update — 2026-12-11 09:34 UTC

V6-001 produced the first real raw trace. The packaged `verify_job_envelope()` path independently validated its one-shot spec/reservation, protected child markers, complete runner source pins, ledger, and raw trace hash with Torch absent: `aa_001_envelope_audit.json` reports PASS. The separate Torch-free raw A/A rescore is `aa_001_rescore.json`. The adapter `process_job()` accepts capture or generation jobs, not `kind=aa`, so its capture/generation consumer path remains untested on a live job; no claim of end-to-end postprocessor validation is made. Latest light gate 2026-12-11T09:30:14.767592Z is blocked at 4,499,746,816 B available and 1,799,898,726 B cap; one slot (V6-001) used.

---

# V6 independent post-run adapter audit

**Adapter/code audit completed:** 2026-12-11 04:58 UTC. Resource status synchronized at 2026-12-11 08:50 UTC.  
**Status:** adapter checks pass; no V6 model trace has been produced.

## Defect found before spending a model slot

The original post-run adapter contained a `validate_header()` call on synthetic two-field placeholder rows that could not satisfy its own header contract. If left in place, every completed job would fail before producing the `cases.jsonl`, `contract.json` and `rescore.json` consumed by the packaged V6 fitter/decision tools. It also materialized the entire raw generation trace, including physical frame arrays, in Python objects. This could multiply the memory cost of a raw trace capped at 350 MB.

## Lab-only repair

- Removed the impossible placeholder validation; the actual persisted first/last rows now receive the check.
- Parse job metadata and raw JSONL in bounded passes. Capture keeps only its 96 teacher rows; generation scores each event row immediately and retains a compact per-position record rather than all physical frames.
- Free-run records are validated in raw order, with target-free prompts and generation records. Corpus targets are opened only after the raw trace proves all free-generation rows were emitted before posthoc scoring. The pinned corpus manifest supplies free-generation accuracy labels; the optional label file is checked only for requested teacher NLL and must agree with the manifest.
- Independently calculate float64 `X @ W`, compare it to SLL logits, reconstruct actual GPT-2 token bytes, and verify physical event gating, prefixes, EOS/stop reason, dynamic rollback, frozen weights, source pins and trace provenance.
- The loader now checks the exact pinned `vocab.json`, `merges.txt` and tokenizer source hashes. Derived files are idempotent and a stale/different artifact is never overwritten; there is no replace-based fallback.
- Added the rescorer’s own SHA-256 to derived provenance.

## Verification

The formal no-Torch suite reports **59/59 PASS** (13 package, 28 runner contract, 18 postprocessor), 0 failures/errors/skips; compilation passed. The postprocessor tests include synthetic capture handoff through the packaged `paired_fit.read_job()`, a provenance-bound synthetic comparison bundle, exact tokenizer pins, linear rescore, byte decoding, no-event output, free-before-teacher order, leakage rejection, capture alignment, nonfresh-zero features and immutable derived outputs. Peak process memory was 0.59 GB under the fixed limiter; `torch_imported=false`. Latest light-only resource check (2026-12-11 08:50:10 UTC) remains below both fixed RAM gates: 4,823,367,680 B available, 1,929,347,072 B cap; model slots used remain zero.

The first test invocations exposed test-fixture or expected-value mistakes; all logs are retained (`v6_postprocess_harness_limited.log`, `_2` through `_10`). The latest authoritative run is [`v6_postprocess_harness_limited_10.log`](v6_postprocess_harness_limited_10.log), with machine-readable summary [`v6_harness_tests.json`](v6_harness_tests.json). No raw model trace existed to run through the adapter, so this is not live-run validation.

## Hashes

- `postprocess_v6.py`: `c1ea6b7772291e577a87b8d65d243d2084cf4b47ca54f3e43eae82ddb14abc90`
- `test_postprocess_v6.py`: `d30ea249e98f1b28fa2be44ce512c515ef671bed433a759931d70388b6e11450`
- `run_v6_contract_tests.py`: `e935231cea3b266003b6beee9c4e1c0a1d01b351b6409d8f1f58edb0fefb44d4`

## Limits and next step

The synthetic consumer handoff establishes the capture schema, but full `process_job()` envelope/rescore has not been exercised on an actual terminal raw trace. The next eligible V6 model job must be A/A and remains gated by the fixed light resource criteria. Latest resource snapshot [`light_20261211_052012.json`](resource_checks/light_20261211_052012.json): available RAM 4,486,090,752 bytes (1,013,909,248 below the 5,500,000,000-byte floor), calculated cap 1,794,436,300 bytes (205,563,700 below its independent 2,000,000,000-byte minimum), disk 20,484,775,936 bytes and CPU 1.1%. Across all 12 light snapshots, none passed; the maximum available RAM was 5,250,367,488 bytes. See `v6_resource_history_20261211_0524.json`. No full preflight, Torch import, model start or slot use followed the latest check.


## Final capture repair and pinned rescore — 2026-12-11 11:40 UTC

The full captures V6-009..017 were normalized to separate immutable `derived_v3` directories. The capture rescore `trace_sha` is the SHA of normalized `cases.jsonl`, matching the original pinned `paired_fit.py` contract; `raw_trace_sha256` remains separately recorded in the rescore/contract. `paired_fit.py` was restored from the supplied V6 package and its SHA was verified as `7942a6de5deb9adb93a80d5239432fe6a39cfa08249a7662aa8423b44dbdeeb2`. The temporary fitter edit is retained separately as a non-authoritative development file. Targeted postprocess tests: 22/22 pass. Earlier incomplete/incorrect `derived_v2` artifacts remain preserved but are not used; `derived_v3` is authoritative.
