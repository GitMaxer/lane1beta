# SPEECH-016R — evidence report

**Overall status: `RUNTIME_EXPERIMENT_COMPLETE / QUALITY_PARTIAL / REPLICATED_ACQUISITION_NOT_DEMONSTRATED`.** The fixed four-seed runtime experiment completed and the saved raw JSONL passed independent rescoring. Scientific acceptance is partial: the held-out quality threshold passed on three of four seeds, while replicated skill acquisition was not established.

## Protocol integrity

- The new task archive SHA-256 is `8240386a444645a3d06b30bab53e64c11492862c2a6243dd4a5e2366be3d2908`. The SPEECH-016R repair manifest was verified; task and nested SPEECH-015R inputs remained pinned. The exact frozen runtime-plan SHA-256 is `a791adb6c62fb078defc4ad661f2c20bba4212f63c34371361fc5538370f35fd`.
- Used the existing isolated Python 3.14.6 environment `reports/speech/.venvs/speech013r_py314/Scripts/python.exe`; no environment recreation or package updates.
- Preflight passed: actual import/API and source-pin checks, static unresolved-name check, 90 tests (30 SPEECH-016R plus 60 inherited), and full mock orchestration for all four required seeds.
- Required command gate passed: `protected_command_validation.status=PASS`, `model_started=false`, `torch_imported=false`; exact validated child argv and plan SHA were recorded before launch. The validated dry check created neither a model output nor launch ledger.
- Resource gate passed with 17,111,343,104 bytes total RAM, 5,934,632,960 available before launch, and a protected cap of 2,373,853,184 bytes. Limits remained 55% total RAM / 40% available RAM / 40% CPU, CPU-only, one thread, internal 100-second deadline and external 120-second watchdog.
- One model-job was launched. Ledger status is `COMPLETED`, return code 0, attempt count 1, retry disabled. The protected process completed in about 45 seconds and recorded a 1.02 GB peak under a 2.35 GB Job Object cap.

## Fixed scientific design

The run followed the exact plan without changing seeds, examples, schedules, learning budget or acceptance thresholds: seeds `20262500–20262503`; Frozen and Diagonal Legacy; 32 train and 32 held-out examples per seed; 16 minibatches of 8; checkpoints 0, 8 and 16. The true native `SLL.learn()` credit path was captured (128 native captures per seed; 512 total), with the prescribed four physical ticks, one decoder frame and denominator 4. No mathematical reference substituted for native credit.

Independent rescore validated 3,073 JSONL records, the runtime-plan hash, persisted summaries, complete branch support, zero target leakage in forward rows, 2,952 distinct replay IDs, and 10,272 distinct tick IDs. The independently computed seed summaries match the persisted job terminal.

## Held-out results

NLL gain is `Frozen step 0 NLL − Diagonal Legacy step 16 NLL`; each held-out split has 32 examples and 32 eventful examples. The protocol requires NLL gain ≥0.005 with no lost correct predictions on every seed for the four-seed quality screen. Acquisition additionally requires at least four new correct answers on every eligible seed; all four seeds were eligible by headroom.

| Seed | Frozen held-out correct / 32 | Diagonal Legacy step 16 correct / 32 | Held-out NLL gain | Quality | Acquisition |
| --- | ---: | ---: | ---: | --- | --- |
| 20262500 | 18 | 23 | +0.013037 | Pass | Pass (+5; 0 lost) |
| 20262501 | 19 | 25 | +0.018542 | Pass | Pass (+6; 0 lost) |
| 20262502 | 17 | 17 | +0.004672 | **Fail** (below 0.005) | Not demonstrated |
| 20262503 | 23 | 23 | +0.014461 | Pass | Not demonstrated |

Across the four equally sized held-out splits, mean NLL gain was `+0.012678`, and correct predictions increased by 11 overall (77 to 88 of 128), with no seed losing a correct answer. This aggregate does not override the per-seed acceptance gate. Quality passed on 3/4 seeds, so `quality_all_four=false`. Acquisition passed on two seeds, but all four seeds were eligible and the requirement is that all eligible seeds pass; therefore `replicated_acquisition=false`.

## Interpretation and limits

The runtime protocol and Native Language-Credit route completed successfully. The evidence supports a consistent held-out NLL improvement and gains in exact correctness on two seeds. It does **not** establish replicated acquisition across the prescribed seed set. Seed `20262502` missed the NLL threshold narrowly and showed no top-1 gain; seed `20262503` met the NLL threshold but showed no top-1 gain. Do not describe the result as a replicated language skill or as general useful speech.

No additional experiments or parameter tuning were performed. SPEECH-017 was not started.

## Integrity and artifacts

Production hashes remained unchanged:

- `ziwago/cortex/moe_cortex.py`: `491adf2654d8a3ed27e5bc0e41b8dc8f40de91f3a3095164c727cc4628b47231`
- `ziwago/cortex/spiking_language.py`: `ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4`

Production, checkpoint, physiology, event gates, existing `Mesh.learn()` rules, and Normalization VJP were not changed. The evidence archive contains the exact task package, executed source/hash provenance, preflight and mock logs, launch ledger, protected limiter/resource log, native raw captures, independent rescore and this report. It excludes the Python environment and model/checkpoint payloads.
