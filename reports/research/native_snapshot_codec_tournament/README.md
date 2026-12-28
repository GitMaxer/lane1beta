# Lane 1 — private snapshot codec tournament
**28.12.2026 · P0 optimization experiment · no runtime admission**

Продолжение [оптимизационного исследования](https://github.com/GitMaxer/lane1beta/blob/3483767735bd49e0edbdc2531bdf9b4c806b11c3/reports/research/optimization_research_20261228_1h/NOTES.md). Измерен не искусственный random tensor benchmark, а production private transient snapshot route на свежем disposable native Flat: текущий stock zlib1, уже существующий opt-in raw budget, и отдельные lossless codecs LZ4 / Zstd / Blosc2 LZ4 с shuffle/bitshuffle.

**Вывод: не активировать новый codec по умолчанию.** Zstd дал ~43% меньший packed payload на реальном full-BPE route, но не ускорил устойчиво end-to-end evaluation. Все кандидаты провалили строгую paired ≥10% screen с non-increasing RSS. Это полезный отрицательный результат, не неисправность и не опровержение выигрыша на 16×1024. Текущая 4×512 CPU geometry не репрезентативна для полного 16×1024/GPU. Приоритет дальнейшей оптимизации — измерить реальные hot readbacks/копии и долю codec на большой геометрии, а не переносить микробенчмарк без Amdahl.

## Source and execution

- Runtime parent `66bd740a94804974921c4d4e96e6f6cfeeb805ce`, runtime-source SHA256 `6dac19019ffd18de570809a18b61409f04dbf9e8f2e64d51bbcab8c42f206f99`. New files were untracked in the isolated checkout; each run records their separate SHA256 as well as native source identity, neither file changed during runs. No change under `ziwago/`; no checkpoint, main, user computer or private data accessed for execution.
- Linux cloud CPU, one Torch/BLAS thread; Python 3.12.16; Torch 2.16.0+cpu, NumPy 2.5.5, LZ4 4.4.5, Zstandard 0.25.0, Blosc2 4.18.0 (optional packages installed only in temporary test environment). Seed 71, 4×512. Why not 4×256? Current private pack cutoff is **1 MiB per tensor**; 512×512 FP32 actually reaches it, without lowering the threshold. No heavy user-machine work, GPU or paid compute.
- One cold + three warm fixed public lexical prompts per arm; fresh independent process per arm, same host. Pilot 5 registered BPE labels; full 50,257 GPT-2 BPE labels in canonical order, actual per-position candidate and learned-inventory counts verified from raw native evidence. No shortlist in full runs. No trained A/B claim: fresh untrained owner, no skill fit.
- Order (sequential, not full randomized Latin square): pilot stock → LZ4 → Blosc2-bitshuffle → existing raw → Zstd → Blosc2-shuffle → stock2; full stock → Zstd → existing raw → stock2. Full shortlist of **codecs**, not tokens, chosen after payload microbench: Zstd had smallest total packed payload, raw is existing policy control. Other codecs were not run full. Stocks bracket the timing drift; not enough independent seeds for a production claim.

## Actual receipts

All 11 processes exit 0. **44/44 timed native evals** (28 pilot, 16 full); 176 physical clock ticks across these timed evaluations (additional untimed microbench generation not counted); **88/88 actual eventful decision positions**, including full 32/32 with all 50,257 BPE candidates. Every evaluation used actual strict `evaluation_context(strict_content=True)` with stock backup/cache; exact same-owner full runtime before/after SHA (including RNG) and clock rollback. For all **36/36 nonbaseline paired results** (including repeated stock), output SHA after excluding only native `latency_ms`, observed counts/ticks and projected complete post-generation native state SHA match the corresponding stock prompt. Post-state projection normalizes only the explicitly recognized process-local apical cache object/storage identities using the same rule as the existing default-parity probe. Raw same-owner rollback SHA is never projected. No claim of byte-identical independently initialized pointer addresses.

The 4 raw stock-pilot responses are `green yellow`, `green yellow`, `green purple`, `yellow yellow`. Full stock responses are `incurarte`, `PrefSimilarly`, `alysesilton`, `map External` (see raw response receipts). **0/44 learned EOS; all terminate at token budget, so this is not language-quality or retention evidence.** The parity comparison intentionally checks native behavior of an untrained organism, including incorrect output, without any inference masks.

Production path remains the actual `moe_cortex.export_runtime_paths` / load-runtime recursion with native private pack cutoff and memoized alias identity. Each compressed arm measured **48 actual pack calls (48 MiB accumulated input), 32 actual unpack calls per eval**. Raw arm uses stock `GenerationSnapshotBudget(256 MiB)`, with 3 unpacked snapshots, 48 MiB actual peak reserved eligible payload, zero packed fallback, accounting valid and zero live charged payload at exit. This is payload budget, NOT process memory cap. The stock original zlib binding is instrumented only, not replaced with the experimental bounded zlib decoder; candidate bindings are installed solely inside this detached isolated CLI process and restored on exit. Public dynamic/export checkpoint representation is unchanged.

## Measurements

Native wall clocks: `eval_s` is measured strict context wall (actual generation, private codec, rollback), minus the separately measured inner projected post-state digest duration; `eval_plus_receipt_s` measures wall including before, inside-post and after/result digest work. No SHA checks are dropped. Codec column reports instrumented native pack/unpack calls (stock decompression timing excludes its following bytearray/tensor-view step; candidates include the guarded decode/view; not identical microbenchmark boundary). Payload bytes count compressed data only, not packet metadata/allocator overhead. Process peak = Linux ru_maxrss including owner initialization/earlier trials; sample peak = 10 ms approximate RSS maximum during timed eval+receipt, initial and final samples included. A large initialization peak can obscure per-eval extra live storage. Each arm ran a fresh child to avoid cumulative high-water contamination.

### Pilot (5 BPE candidates)
| Режим | Eval cold, s | Eval warm median, s | Eval + receipt warm, s | Codec warm, ms | Packed payload warm, MiB | Process/sample peak RSS, MiB | Paired warm Δ vs faster stock | Gate |
|---|---:|---:|---:|---:|---:|---:|---|---|
| stock-pilot | 1.169 | 1.138 | 5.443 | 83.6 | 0.987 | 611.3 / 611.6 | +0.0%, +0.0%, +0.0% | NO |
| lz4-pilot | 1.482 | 1.061 | 4.861 | 108.6 | 1.310 | 611.8 / 612.0 | +10.7%, -0.3%, +11.5% | NO |
| bitshuffle-pilot | 1.116 | 0.991 | 4.846 | 68.4 | 3.815 | 624.6 / 625.0 | +12.9%, +7.3%, +10.2% | NO |
| raw-pilot | 1.037 | 0.989 | 5.075 | 0.0 | raw 48 MiB reserved | 613.4 / 613.6 | +13.6%, +6.5%, +17.1% | NO |
| zstd-pilot | 1.060 | 1.089 | 5.249 | 74.3 | 0.565 | 616.2 / 616.3 | +7.5%, -6.7%, +13.8% | NO |
| shuffle-pilot | 1.271 | 1.051 | 4.865 | 73.7 | 2.200 | 625.1 / 625.4 | +4.6%, +7.8%, +16.8% | NO |
| stock2-pilot | 1.549 | 1.231 | 5.930 | 84.3 | 0.987 | 611.4 / 611.7 | -7.2%, -16.3%, -4.1% | NO |

Warm stock medians vary 1.138 → 1.231 s (~8% across bracket). LZ4's native codec calls were themselves slower than stock despite an apparent pilot end-to-end difference. Blosc2-bitshuffle reduced the instrumented codec wall but increased payload and RSS; raw bypasses the codec but is existing policy. None met the paired latency+memory requirement.

### Actual full BPE vocabulary (50,257 candidates)
| Режим | Eval cold, s | Eval warm median, s | Eval + receipt warm, s | Codec warm, ms | Packed payload warm, MiB | Process/sample peak RSS, MiB | Paired warm Δ vs faster stock | Gate |
|---|---:|---:|---:|---:|---:|---:|---|---|
| stock-full | 1.663 | 1.614 | 7.259 | 83.2 | 0.987 | 886.6 / 732.1 | +0.0%, -42.7%, +0.0% | NO |
| zstd-full | 2.330 | 1.623 | 6.865 | 81.5 | 0.565 | 885.0 / 738.8 | +8.3%, -15.1%, -16.9% | NO |
| raw-full | 1.995 | 1.559 | 7.236 | 0.0 | raw 48 MiB reserved | 886.1 / 738.7 | +16.1%, -10.6%, -65.9% | NO |
| stock2-full | 1.821 | 1.774 | 7.499 | 80.9 | 0.987 | 886.3 / 732.1 | -16.6%, +0.0%, -21.1% | NO |

Full warm stock bracket 1.614 / 1.774 s (~10% median variation, also substantial per-prompt variation). Zstd warm packed-data median 0.565 MiB vs stock 0.987 MiB (42.8% smaller), codec 81.5 ms vs stock 83.2/80.9 ms. But warm evaluation 1.623 s, below neither stock bracket robustly per prompt; receipt 6.865 s is descriptive only, cannot attribute it to a smaller codec. Actual sample peak 738.8 MiB vs 732.1/732.1 stock, despite absolute process high-water ~885 vs ~886 MiB. Existing raw had variable speed and also failed; no new raw implementation.

**Strict observed screen:** all warm prompt reductions must be ≥10% against the faster of its *two* paired stock observations, native result/post-state parity exact, and both process/sample peak RSS ≤ both stock peaks. A whole-workflow claim additionally requires ≥10% receipt-inclusive improvement for every warm pair. All candidates fail. Even PASS on this small panel would not imply runtime admission: still need independent seeds, full geometry and prospective correctness/generation gates.

### Bounded codec microbench
On a separate untimed real native generation, sample first 4 distinct eligible `u_syn` and 4 `eligibility` tensors in the actual native path inventory. Each codec includes bounded decoder, SHA256 content guards, and exact byte comparison. zlib1 here is the **bounded experimental** reference, not the native stock unbounded decoder; raw here is a copied byte packet, not the native raw-budget clone path.

| Bounded codec | Samples | Raw bytes | Packed payload bytes | Encode, ms | Decode, ms | Exact |
|---|---:|---:|---:|---:|---:|---:|
| zlib1 | 8 | 8388608 | 284617 | 14.46 | 10.65 | 8/8 |
| raw | 8 | 8388608 | 8388608 | 10.08 | 8.80 | 8/8 |
| lz4 | 8 | 8388608 | 383476 | 11.19 | 11.00 | 8/8 |
| zstd | 8 | 8388608 | 183146 | 8.16 | 6.70 | 8/8 |
| blosc2-shuffle | 8 | 8388608 | 702135 | 7.69 | 5.65 | 8/8 |
| blosc2-bitshuffle | 8 | 8388608 | 1179044 | 6.97 | 6.00 | 8/8 |

All 48/48 round-trips exact. Blosc2 bitshuffle is excellent on nearly zero eligibility (128 B across four 1 MiB tensors) but much worse on sampled u_syn (1,178,916 B); Zstd had lower total payload, illustrating why a synthetic single distribution is misleading. Full per-field rows retained in stock pilot JSONL.

## Implemented and checked

- `tools/probes/private_snapshot_codec.py`: detached immutable packet, trusted FP32 byte geometry bound ≤8 MiB, SHA256 of raw/stored bytes, strictly bounded zlib/LZ4/Zstd/Blosc2 decode (header/size/EOF/trailing/dst admission as applicable), exact decoded length, no public checkpoint reader. Private self-produced payloads only; this does not authenticate adversarial packets or make C-backed decompression a sandbox.
- `tools/probes/native_snapshot_codec_tournament.py`: isolated CLI, actual stock pack/unpack instrumentation, candidate replacement restricted to private codec class/module binding during the test, native raw budget reused. No production global patch or API activation. Separate raw results and rollback/physical evidence; no untrusted archive decoding.
- `tools/probes/summarize_snapshot_codec_tournament.py`: independent JSONL aggregation of exact paired native receipts, including actual vocabulary counts and event availability; rejects mismatched cohorts and incomplete rows, uses two stock brackets, reports paired strict screen without admitting anything.
- `tests/test_private_snapshot_codec.py`: signed zero, arbitrary NaN payload bits/Inf, exact FP32 bytes; malformed/truncated/trailing and overbound decode; native selective export/load memo identity (shared alias, one pack/unpack) at unchanged cutoff, unchanged public tensor export, exception-safe binding restoration; conservative paired timing and parity screen. Raw existing production budget separately tested in adjacent suite.
- **37/37 CPU tests passed** (20 new + all 17 existing `tests/test_generation_snapshot_budget.py`), focused combined command below. Full repo CI not run locally; no CI success claim.

[summary.json](summary.json) contains aggregate statistics and per-run SHA256. [receipts.tar.gz](receipts.tar.gz) holds 11 exact JSONL files with native raw outputs, decision evidence, timing, physical tick counts, codec stats, SHA/rollback and 48 native payload micro rows. Archive is 46,630 B, SHA256 `7aced5d18d2bf711c4b860fe25b62325e4986e5e6b5e1d9938cc9e88bd92fa58`; contains only public fresh-fixture data and hashes, no raw model/checkpoint bytes.

## Reproduce

Install project CPU dependencies and optional isolated codec packages at the versions above. Provide only official public GPT-2 `<assets>/data/gpt2/vocab.json` and `merges.txt`; SHA256s verified against existing repository pins (`196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783`, `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5`). Use fresh new output paths. Linux cloud CLI:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 215s \
  python tools/probes/native_snapshot_codec_tournament.py \
  --arm stock --assets /path/to/public-assets --output stock-full.jsonl \
  --seed 71 --vocabulary full --repeats 4 --max-seconds 200

# Repeat independently for zstd, raw, then stock (new output path).
# Pilot: --vocabulary pilot; order above, --micro on first stock only.
python tools/probes/summarize_snapshot_codec_tournament.py \
  --run stock=stock-full.jsonl --run zstd=zstd-full.jsonl \
  --run raw=raw-full.jsonl --run stock2=stock2-full.jsonl

python -m pytest -q -p no:cacheprovider tests/test_private_snapshot_codec.py \
  tests/test_generation_snapshot_budget.py
```

This Linux process-RSS probe does not run on the user Windows machine. For any future local heavy experiment follow AGENTS.md and `tools/limited_run.py` instead of Linux timeout. Do not copy the CLI global binding approach into production: candidate integration would require a separately reviewed owner-/task-scoped policy, full malformed/rollback/identity guard suite, independent seeds and measured end-to-end benefit at deployment geometry. No activation or merge authorized by these results.
