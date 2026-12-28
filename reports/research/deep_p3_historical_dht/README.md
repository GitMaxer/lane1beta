# P3 historical complete scan — independent focused qualification

Exact input static code SHA256 `f93d5b3415ce0869b5749984b8be5ac6a328677df90fd7a773fb75e722bb9144`, tests `efa7c643e85428440f106c14ff4eaf2119f0d663d6d4dde99b4c8dcaef3a99c3`, two-file patch `1a121a470e96a63ee2e91c44e3e475e761b2a21ab395c56e448e2e14b5dc03e4`. All verified before execution. No code change from the static review.

Reference Deep V586 `8520ac54245c2c875f3b9635bd083af303426b50`, original source blob `8d002772a82d6dc71260a014d7ae871cb5d2d63a`. Exact previously reviewed main `8b062c2f1d95aae4cd34eb0c88a55b65e3a6bc44`. Only detached historical arithmetic; no native source, owner, live freshness/current receipt, compaction, loader, archive, inference or stock approximate substitution.

## Focused tests

**29 passed**, 1 unrelated pytest dependency deprecation warning, 0.18 s pytest time, peak RSS 39,740 KiB. One-thread environment, startup memory gate ≥4.5 GiB, shared memory floor 1.5 GiB and per-process 0.6 GiB /120 s watchdog. Independent literal scalar raw sum/rank/hit exact comparisons across six geometries, including block length1 and non-power-two sizes, tie/inactive DG, exact tuple dedup, typed signed-zero/bool receipt tampering, malformed inventory/query, pre-scoring joint work rejection, immutable historical receipt. Equal-valued historical content deliberately reproduces identical receipt; no claim of native owner or ABA detection.

## Measured pure synthetic workload

Four fixed capacity panels (32,64,512,1024), original pre-bind code inputs from deterministic synthetic fixture, four shards ×16 blocks ×64 symbols, 12 distinct queries or 24 repeated with 6 unique, three alternating repetitions per cell. All **864 packed-vs-independent-literal-scalar exact query comparisons** match raw scores, rank and hit counts; 1,728 comparisons counted over all four arms including scalar baseline and scalar dedup. Packed timings include input validation and receipt hashing; scalar baseline has no receipt hashing. Build is measured separately. Peak RSS benchmark 15,232 KiB; logical estimate is not a measured reduction.

| Capacity/workload | Scalar ms | Scalar dedup ms | Packed ms | Packed dedup ms |
|---|---:|---:|---:|---:|
| 32 distinct | 2.012 | 2.003 | .841 | .818 |
| 32 repeated | 4.046 | .994 | 1.768 | .527 |
| 64 distinct | 3.868 | 3.903 | 1.503 | 1.635 |
| 64 repeated | 8.368 | 1.978 | 3.102 | .910 |
| 512 distinct | 37.429 | 35.312 | 16.502 | 11.032 |
| 512 repeated | 69.985 | 18.582 | 25.245 | 6.269 |
| 1024 distinct | 74.661 | 67.593 | 22.154 | 24.157 |
| 1024 repeated | 148.697 | 39.419 | 42.165 | 10.855 |

Measured 1024 packed build 13.292 ms; exact repeated dedup reduces actual scored historical rows from 24,576→6,144. Distinct dedup can be slower, as measured at 64/1024; no automatic dispatch policy proposed. These are isolated CPU synthetic numbers only, no native freshness/refresh/whole-inference, hardware/energy or stock approximate LSH comparison. Real P3 native window lifecycle and mixed mutation/query cost remain separate.

Reproduce from the repository root:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m pytest -q -p no:cacheprovider tests/test_deep_research_historical_exact_dht.py
python -m tools.probes.benchmark_historical_exact_dht
```

Raw timing samples in `benchmark.json`; source/fixture seed and independent oracle in the benchmark script. No external data or writes; no release or promotion. Historical receipts are immutable, non-executable diagnostic values only.

## Exact published current-main receiver

The separate candidate is based directly on publicly fetched `66bd740a94804974921c4d4e96e6f6cfeeb805ce`, tree `70636cd37afd5fc94e73d588c4781f1162daa692`. The two-file candidate patch SHA above applied unchanged after `git apply --check`. Source/test byte hashes remain exact. Current checkout focused test run: **29 passed**, 0.29 s pytest, peak RSS 40,900 KiB, one unrelated dependency deprecation warning. The exact test file is registered in the existing explicit primary CPU workflow list. Benchmark script and raw synthetic evidence are carried unchanged from the prior pure qualification (not a rerun against native sources).

Independent standard-library typed-digest computation on 233 native Python files before and after the patch reproduced `6dac19019ffd18de570809a18b61409f04dbf9e8f2e64d51bbcab8c42f206f99`, the published STEPGUARD native aggregate. No `ziwago/` path or existing native source guard changed. This does not requalify or modify the published #30 release; no full CI/G3 rerun or native owner is claimed by this detached follow-on. No default activation.
