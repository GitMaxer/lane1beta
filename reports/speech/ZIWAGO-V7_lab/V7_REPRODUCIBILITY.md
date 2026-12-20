# V7 reproduction and evidence guide

Run from `C:\Users\yarma\Desktop\Ziwago18` in the checked Python 3.14.6 environment. The production tree currently contains the V7 opt-in changes. Do not apply their patches to it again.

## Runtime configuration

```powershell
$py = "reports/speech/.venvs/speech013r_py314/Scripts/python.exe"
```

All heavy processes use the existing Windows Job Object limiter at **RAM 13% / CPU 30%**. Do not raise either limit. No checkpoint is required or loaded.

## Addressed test record

The recorded V7-targeted suite is [v7_targeted_tests_latest.log](v7_targeted_tests_latest.log): 15 tests, `OK`. It covers query-mode selection/ordering, multi-pole preservation, RNG invariance, serialization, pool parity, silence, and old-state loading. Source files and the test modules are included in the evidence ZIP. Production and diagnostic scripts also passed `py_compile`.

For a fresh disposable copy only, the test command is:

```powershell
$code = 'import sys,unittest,importlib; sys.path.insert(0,r"C:\Users\yarma\Desktop\Ziwago18"); sys.path.insert(0,r"C:\Users\yarma\Desktop\Ziwago18\tests"); suite=unittest.TestSuite(); loader=unittest.defaultTestLoader; [suite.addTests(loader.loadTestsFromModule(importlib.import_module(n))) for n in ("test_v7_query_preparation","test_v7_sll_pool")]; result=unittest.TextTestRunner(verbosity=2).run(suite); sys.exit(not result.wasSuccessful())'
& $py -I -B -c $code
```

## Query preparation results

Three paired DEV seeds completed: `20264018/repair4`, `20264019/001`, and `20264020/001`. Each has its raw `paired_generation.jsonl`, TRAIN feature capture, summary, and independent post-generation rescore under `output/seed_*`. Aggregate results are in [dev_aggregate_v7.json](output/dev_aggregate_v7.json). The development threshold was not met (+3 joint first-two tokens vs +4 required); no angle-control or confirmation seed was run.

To independently rescore an existing completed seed without running a model:

```powershell
& $py -I -B reports/speech/ZIWAGO-V7_lab/rescore_v7.py `
  --summary reports/speech/ZIWAGO-V7_lab/output/seed_20264018_repair4/paired_generation_summary.json `
  --labels reports/speech/ZIWAGO-INNOVATION-V6_lab/output/labels_dev_v6.json `
  --output $env:TEMP/v7_rescore_seed_20264018.json
```

## SLL pooling results

The isolated SLL forward comparison is [sll_pool_benchmark.json](output/sll_pool_benchmark.json). It uses the manifest-pinned V6 TRAIN trace, six-class TRAIN ridge W, CPU single-thread execution, 30 alternating pairs per combination, and covers windows 1/4/17, fresh/silent events, and full/subset vocabularies.

The full-request paired comparison is [pool_full_request_on_off_retry2.json](output/pool_full_request_on_off_retry2.json), with raw paired records in `output/pool_full_request_rows_retry1.jsonl` and `output/pool_full_request_rows_retry2.jsonl`. The first four requests completed and were flushed before a progress-print `TypeError`; after fixing that reporting bug, the remaining 20 were measured without rerunning the first four. Both parts use seed `20264018`, the same consistent TRAIN-fitted W, E/T, query mode, 24 V6 TRAIN prompts, 17-tick recovery policy, and 13%/30% limiter. Generation received prompt text only; target labels were not supplied to the route.

The full-request pool comparison is already complete and its ledger was consumed. **Do not run the model benchmark again in this lab.** The source is kept at [benchmark_pool_full_request_v7.py](benchmark_pool_full_request_v7.py) for audit. Two earlier harness failures are preserved as logs and do not replace the completed paired measurement.

## Patch application

The current working tree already contains both V7 changes. Independent patches are:

- [query_preparation.patch](deliverables/query_preparation.patch)
- [sll_pool_before_projection.patch](deliverables/sll_pool_before_projection.patch)

They were validated against the matching pre-V7 sources under `deliverables/patch_validation_2/`; applying them again to the current source will duplicate the change. The SLL patch pin is documented in its header and in `deliverables/production_source_sha256.json`.

## Current decisions

- `query_preparation_mode` default remains `native`; use `consistent` only in an explicitly requested research comparison.
- `pool_before_projection` default remains `False`; it is valid only for frozen inference windows longer than four frames. The 17-frame SLL kernel is 20.26–22.15% faster; the full request p95 changed by +0.13% and generated ID/event parity was 24/24.
- The old [ZIWAGO-V7_evidence.zip](ZIWAGO-V7_evidence.zip) was not overwritten. The new, complete three-seed package is [ZIWAGO-V7_evidence_complete.zip](ZIWAGO-V7_evidence_complete.zip).
