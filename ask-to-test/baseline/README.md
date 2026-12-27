# Baseline on current main (2026-12-27)

Source `1a055539cb67f38c68f983d349c4dc9464847e33`, CPU PyTorch 2.14.1+cpu, Python 3.12, two torch/OMP/MKL threads. No production checkpoint or training. The focused ZANO promotion, causal repair, horizon, offline boundary, tick atomicity and native generation rollback suite passed **64/64** (`main-regression.log`); collection of the complete public active `tests/` tree returned **6,867 tests collected** (`main-collection.txt`), not 6,867 passed. Run exact command:

```sh
python -m pytest -q tests/test_zano_promoted_references.py tests/test_zano_causal_genome.py tests/test_zano_structural_repair.py tests/test_zano_adaptive_horizon.py tests/test_zano_offline_boundary.py tests/test_phase1_tick_atomicity.py tests/test_wave34_native_generation_rollback.py --disable-warnings
python -m pytest tests -q --collect-only
```

## Full native constructor / real BPE/VSA geometry

`native_geometry_probe.py` initializes actual `ZiwagoPureSynapticDialogueOrganismV14.__init__` and `CoincidenceLanguageLoop` (not the mock tokenizer/tiny-core constructor). Uses public OpenAI GPT-2 assets from https://openaipublic.blob.core.windows.net/gpt-2/models/124M/encoder.json and `vocab.bpe` placed as `data/gpt2/vocab.json` and `merges.txt` under a separate disposable assets root. SHA-256 verified in every receipt. Inputs are eight original short English prompts mapped through the real native `encode_text` → `compute_stimulus_vec64` → `life.present` → real Mesh → SLL scores. Register only 44 genuine BPE candidate IDs (including EOS), freeze all learning; stock c_m=1, refractory=2, stochastic=True, normal weights and route selection. No forced [0,1] routing; native four ticks per window, auto-lock within each window. One warmup excluded. On Linux use bounded subprocess RSS/wall guard, on Windows use repository `tools/limited_run.py`. Exact repeat is continued state, not independent samples.

| Shape | eventful windows / total | physical ticks | median ms/tick | active-cell spikes | whole cortex spikes | peak one active zone | peak process RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4×256 | 4/4 | 16 | 14.24 | 38.94% | 19.47% | 100% | 378.5 |
| 8×512 | 16/16 | 64 | 25.23 | 21.76% | 5.44% | 100% | 582.9 |
| 16×1024 | 16/16 | 64 | 37.05 | 20.78% | 2.60% | 100% | 2229.6 |

Every measured score vector finite; all eight or sixteen zones visited at corresponding sizes. At 16×1024, although all 16 token windows contain a native event, 31/64 individual physical ticks had no final zonal Mesh winner, and 18/64 had >50% spike fraction in at least one active column. In 10/64 physical ticks >50% of all active cells fired. This sharply illustrates why full-cortex average rates, single-zone burst rates and token-event coverage should never be conflated. Timing includes present+SLL predict and synchronization, excludes stimulus construction/reporting; not training or complete free-generation throughput. 44 BPE candidates, no trained weights or full G3; no semantic correctness claim.

Files `main-*.jsonl` store every physical frame's active ids, actual spike counts, denominators, final Mesh winner count, window event and timing. `main-*.stderr` record resource guard outcomes. To reproduce from pinned source checkout, set PYTHONPATH to that checkout and use the explicit probe, seed 71, 2 repeats ×8 windows (4×256 pilot 1×4).
